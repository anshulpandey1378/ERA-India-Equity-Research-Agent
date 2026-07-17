#!/usr/bin/env python
# coding: utf-8
"""
增强估值引擎模块
支持多种估值方法的综合分析
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import logging
import yfinance as yf
from modules.revenue_forecaster import build_dynamic_revenue_forecast
from modules.margin_forecaster import build_dynamic_margin_forecast

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ValuationResult:
    """估值结果数据类"""
    method: str
    target_price: float
    low_estimate: float
    high_estimate: float
    assumptions: Dict = field(default_factory=dict)
    confidence: float = 0.5
    description: str = ""
    eligible_for_synthesis: bool = True
    method_fit_score: float = 1.0
    exclusion_reason: str = ""
    weight_reason: str = ""
    weight_factors: Dict = field(default_factory=dict)


class ValuationEngine:
    """增强估值引擎 - 支持多种估值方法"""

    def __init__(self, financial_data: Dict, peer_data: Dict = None):
        """
        初始化估值引擎

        Args:
            financial_data: 公司财务数据
            peer_data: 同行公司数据
        """
        self.financial_data = financial_data
        self.peer_data = peer_data or {}
        self.valuation_results: List[ValuationResult] = []
        self.current_price = financial_data.get('current_price', 0)
        self.shares_outstanding = financial_data.get('shares_outstanding', 1)

    def assess_valuation_applicability(self) -> Dict:
        """Apply deterministic method-fit gates before calculating a target.

        The gate is deliberately independent of the resulting target price. A
        method is accepted for business fit and evidence quality, never because
        its answer happens to be close to the traded price.
        """
        # Use formal classification fields only. Business summaries often say
        # that an IT vendor serves banking/insurance clients, which must not
        # turn the vendor itself into a financial company.
        classification = " ".join(str(self.financial_data.get(key) or "") for key in (
            "company_name", "sector", "industry"
        )).lower()
        financial_keywords = [
            " bank", "bank ", "banking", "nbfc", "non-banking financial",
            "insurance", "insurer", "credit services", "consumer finance",
            "housing finance", "mortgage finance",
        ]
        matched = [keyword.strip() for keyword in financial_keywords if keyword in classification]
        is_financial_company = bool(matched)
        business_summary = str(
            self.financial_data.get("business_summary")
            or self.financial_data.get("long_business_summary")
            or self.financial_data.get("company_overview")
            or ""
        ).lower()
        diversified_terms = (
            "conglomerate", "diversified company", "diversified business",
            "diversified operations",
        )
        is_diversified = (
            "conglomerate" in classification
            or "diversified" in classification
            or any(term in business_summary for term in diversified_terms)
        )

        ebitda, ebitda_period, _ = self._select_ebitda_for_valuation(
            self.financial_data.get("ev_ebitda_multiple_basis", "trailing")
        )
        accepted_ev_peers, rejected_ev_peers = self._clean_peer_ev_ebitda()
        ev_values = list(accepted_ev_peers.values())
        ev_cv = (
            float(np.std(ev_values, ddof=0) / np.mean(ev_values))
            if len(ev_values) >= 2 and np.mean(ev_values) > 0 else None
        )
        ev_reasons = []
        if is_financial_company:
            ev_reasons.append("Debt is an operating input for financial companies")
        if is_diversified:
            ev_reasons.append("Consolidated EBITDA mixes businesses with different economics")
        if not ebitda or ebitda <= 0:
            ev_reasons.append("Positive period-matched EBITDA is unavailable")
        if len(ev_values) < 3:
            ev_reasons.append(f"Only {len(ev_values)} usable peer EV/EBITDA observations; at least 3 required")
        if ev_cv is not None and ev_cv > 0.50:
            ev_reasons.append(f"Peer EV/EBITDA dispersion is too high (CV {ev_cv:.2f})")

        accepted_pe_peers, rejected_pe_peers = self._clean_peer_forward_pe()
        model_eps = self._calculate_model_forward_eps()
        forward_eps = self._positive_float(model_eps.get("forward_eps"))
        pe_reasons = []
        if is_financial_company:
            pe_reasons.append("Financial-company valuation requires a separate sector-specific framework")
        if forward_eps is None:
            pe_reasons.append("Positive forward EPS is unavailable")
        if len(accepted_pe_peers) < 3:
            pe_reasons.append(f"Only {len(accepted_pe_peers)} usable forward P/E peers; at least 3 required")

        dcf_reasons = []
        if is_financial_company:
            dcf_reasons.append("Industrial FCFF is unsuitable because debt is an operating input")
        if not self.shares_outstanding or self.shares_outstanding <= 0:
            dcf_reasons.append("Diluted shares outstanding are unavailable")

        methods = {
            "DCF": {
                "eligible": not dcf_reasons,
                "fit_score": (0.80 if is_diversified else 0.95) if not dcf_reasons else 0.0,
                "reasons": dcf_reasons,
            },
            "EV/EBITDA": {
                "eligible": not ev_reasons,
                # Method fit measures conceptual suitability. Peer dispersion
                # is scored separately as evidence quality so it is not counted
                # twice in the synthesis weight.
                "fit_score": 0.90 if not ev_reasons else 0.0,
                "reasons": ev_reasons,
                "diagnostics": {
                    "accepted_peers": accepted_ev_peers,
                    "rejected_peers": rejected_ev_peers,
                    "peer_cv": ev_cv,
                    "ebitda_period": ebitda_period,
                },
            },
            "P/E": {
                "eligible": not pe_reasons,
                "fit_score": 0.90 if not pe_reasons else 0.0,
                "reasons": pe_reasons,
                "diagnostics": {
                    "accepted_peers": accepted_pe_peers,
                    "rejected_peers": rejected_pe_peers,
                    "forward_eps": forward_eps,
                    "model_eps": model_eps,
                },
            },
        }
        return {
            "standard_valuation_applicable": not is_financial_company,
            "classification": "Financial company" if is_financial_company else "Operating company",
            "matched_indicators": sorted(set(matched)),
            "reason": (
                "Debt is an operating input for banks/NBFCs/insurers, so industrial EV/EBITDA and standard FCFF DCF are not comparable."
                if is_financial_company else
                "Standard operating-company valuation methods are applicable."
            ),
            "recommended_method": (
                "Price-to-book, residual-income, or financial-sector-specific valuation"
                if is_financial_company else "Only methods passing the business-fit and evidence gates"
            ),
            "is_financial_company": is_financial_company,
            "is_diversified": is_diversified,
            "methods": methods,
        }

    @staticmethod
    def _positive_float(value) -> Optional[float]:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if np.isfinite(value) and value > 0 else None

    def _calculate_model_forward_eps(self) -> Dict:
        """Calculate first-estimate diluted EPS from the report's own forecast.

        EBITDA and revenue come from the first estimate column. D&A, the
        below-EBIT adjustment, effective tax rate, and diluted shares are
        normalized from up to three recent actual income statements. This
        avoids deriving EPS from price or trusting a vendor's opaque forward
        multiple.
        """
        result = {
            "forward_eps": None,
            "forecast_period": None,
            "forecast_revenue": None,
            "forecast_ebitda": None,
            "forecast_da": None,
            "forecast_ebit": None,
            "forecast_below_ebit": None,
            "forecast_pretax_income": None,
            "tax_rate": None,
            "forecast_consolidated_net_income": None,
            "minority_interest_adjustment": None,
            "forecast_net_income": None,
            "diluted_shares": None,
            "source": "Model-derived first-estimate diluted EPS",
            "warnings": [],
        }
        analysis = self.financial_data.get("analysis")
        income = self.financial_data.get("wacc_income_statement")
        if not isinstance(analysis, pd.DataFrame) or analysis.empty or "metrics" not in analysis.columns:
            result["warnings"].append("Forecast analysis table unavailable")
            return result
        if not isinstance(income, pd.DataFrame) or income.empty:
            result["warnings"].append("Historical income statement unavailable")
            return result

        estimate_periods = sorted(
            [column for column in analysis.columns if isinstance(column, str) and column.endswith("E")],
            key=lambda label: int(label[:-1]) if label[:-1].isdigit() else 0,
        )
        if not estimate_periods:
            result["warnings"].append("No forecast period is available")
            return result
        forecast_period = estimate_periods[0]

        def analysis_value(metric):
            row = analysis[analysis["metrics"].astype(str).str.strip().str.lower() == metric.lower()]
            if row.empty:
                return None
            return self._positive_float(pd.to_numeric(pd.Series([row[forecast_period].iloc[0]]), errors="coerce").iloc[0])

        revenue = analysis_value("Revenue")
        ebitda = analysis_value("EBITDA")
        if revenue is None or ebitda is None:
            result["warnings"].append("Positive forecast revenue and EBITDA are required")
            return result

        history = income.copy()
        if "date" in history.columns:
            history["date"] = pd.to_datetime(history["date"], errors="coerce")
            history = history.sort_values("date", ascending=False)
        history = history.head(3)

        def numeric_column(names):
            for name in names:
                if name in history.columns:
                    return pd.to_numeric(history[name], errors="coerce")
            return pd.Series(dtype=float)

        actual_revenue = numeric_column(["Total Revenue", "Operating Revenue", "Revenue", "revenue"])
        actual_da = numeric_column(["Reconciled Depreciation", "Depreciation And Amortization", "depreciationAndAmortization"])
        actual_ebit = numeric_column(["EBIT", "Operating Income", "operatingIncome"])
        actual_pretax = numeric_column(["Pretax Income", "Income Before Tax", "incomeBeforeTax"])
        actual_tax_rate = numeric_column(["Tax Rate For Calcs", "effectiveTaxRate"])
        actual_tax = numeric_column(["Tax Provision", "incomeTaxExpense"])
        actual_minority_interest = numeric_column([
            "Minority Interests", "Minority Interest", "minorityInterest"
        ])
        diluted_shares_series = numeric_column(["Diluted Average Shares", "Weighted Average Shs Out Dil", "weightedAverageShsOutDil"])

        da_ratios = (actual_da / actual_revenue).replace([np.inf, -np.inf], np.nan).dropna()
        below_ebit_ratios = ((actual_pretax - actual_ebit) / actual_revenue).replace([np.inf, -np.inf], np.nan).dropna()
        tax_rates = actual_tax_rate.replace([np.inf, -np.inf], np.nan).dropna()
        if tax_rates.empty:
            tax_rates = (actual_tax / actual_pretax).replace([np.inf, -np.inf], np.nan).dropna()
        shares = diluted_shares_series.replace([np.inf, -np.inf], np.nan).dropna()
        minority_interest_ratios = (
            actual_minority_interest / actual_revenue
        ).replace([np.inf, -np.inf], np.nan).dropna()

        if da_ratios.empty or below_ebit_ratios.empty or tax_rates.empty or shares.empty:
            result["warnings"].append("D&A, below-EBIT, tax, or diluted-share history is insufficient")
            return result

        da_ratio = float(np.median(da_ratios))
        below_ebit_ratio = float(np.median(below_ebit_ratios))
        tax_rate = float(np.median(tax_rates))
        diluted_shares = float(shares.iloc[0])
        minority_interest_ratio = (
            float(np.median(minority_interest_ratios))
            if not minority_interest_ratios.empty else 0.0
        )
        if not 0 <= da_ratio <= 0.30:
            result["warnings"].append(f"D&A/revenue {da_ratio:.1%} is outside 0%-30%")
            return result
        if not -0.30 <= below_ebit_ratio <= 0.30:
            result["warnings"].append(f"Below-EBIT/revenue {below_ebit_ratio:.1%} is outside ±30%")
            return result
        if not 0 <= tax_rate <= 0.50:
            result["warnings"].append(f"Tax rate {tax_rate:.1%} is outside 0%-50%")
            return result
        if not -0.20 <= minority_interest_ratio <= 0.20:
            result["warnings"].append(
                f"Minority-interest/revenue {minority_interest_ratio:.1%} is outside ±20%"
            )
            return result

        forecast_da = revenue * da_ratio
        forecast_ebit = ebitda - forecast_da
        forecast_below_ebit = revenue * below_ebit_ratio
        forecast_pretax = forecast_ebit + forecast_below_ebit
        forecast_consolidated_net_income = forecast_pretax * (1 - tax_rate)
        minority_interest_adjustment = revenue * minority_interest_ratio
        forecast_net_income = forecast_consolidated_net_income + minority_interest_adjustment
        forward_eps = forecast_net_income / diluted_shares if diluted_shares > 0 else None
        if forward_eps is None or not np.isfinite(forward_eps) or forward_eps <= 0:
            result["warnings"].append("Calculated forward EPS is non-positive or non-finite")
            return result

        result.update({
            "forward_eps": float(forward_eps),
            "forecast_period": forecast_period,
            "forecast_revenue": revenue,
            "forecast_ebitda": ebitda,
            "forecast_da": forecast_da,
            "forecast_ebit": forecast_ebit,
            "forecast_below_ebit": forecast_below_ebit,
            "forecast_pretax_income": forecast_pretax,
            "tax_rate": tax_rate,
            "forecast_consolidated_net_income": forecast_consolidated_net_income,
            "minority_interest_adjustment": minority_interest_adjustment,
            "forecast_net_income": forecast_net_income,
            "diluted_shares": diluted_shares,
            "da_to_revenue": da_ratio,
            "below_ebit_to_revenue": below_ebit_ratio,
            "minority_interest_to_revenue": minority_interest_ratio,
        })
        return result

    def _clean_peer_forward_pe(self) -> Tuple[Dict[str, float], Dict[str, str]]:
        """Validate same-basis forward P/E observations."""
        target_ticker = str(
            self.financial_data.get("company_ticker")
            or self.financial_data.get("ticker")
            or ""
        ).upper()
        target_sector = str(self.financial_data.get("sector") or "").strip().lower()
        target_classification = " ".join(str(self.financial_data.get(key) or "") for key in (
            "industry", "business_summary", "company_overview"
        )).lower()
        diversified_terms = ("conglomerate", "diversified")
        target_is_diversified = any(term in target_classification for term in diversified_terms)
        accepted, rejected = {}, {}
        for ticker, data in self.peer_data.items():
            ticker_text = str(ticker)
            if ticker_text in {"peer_ebitda_df", "peer_pe_df"}:
                continue
            if target_ticker and ticker_text.upper() == target_ticker:
                rejected[ticker_text] = "Target company excluded from peer set"
                continue
            if not isinstance(data, dict):
                rejected[ticker_text] = "Peer record is not a metric dictionary"
                continue
            peer_sector = str(data.get("sector") or "").strip().lower()
            peer_industry = str(data.get("industry") or "").strip().lower()
            peer_classification = f"{peer_sector} {peer_industry}"
            if not peer_sector and not peer_industry:
                rejected[ticker_text] = "Peer sector/industry evidence is missing"
                continue
            if target_is_diversified and not any(
                term in peer_classification for term in diversified_terms
            ):
                rejected[ticker_text] = (
                    "Business-model mismatch: diversified target requires diversified P/E peers"
                )
                continue
            if (
                not target_is_diversified
                and target_sector
                and peer_sector
                and target_sector != peer_sector
            ):
                rejected[ticker_text] = (
                    f"Sector mismatch: target '{target_sector}', peer '{peer_sector}'"
                )
                continue
            value = self._positive_float(data.get("forward_pe"))
            if value is None:
                rejected[ticker_text] = "Missing, non-finite, or non-positive forward P/E"
            elif not 2.0 <= value <= 80.0:
                rejected[ticker_text] = f"Outside broad plausibility range (2.0x-80.0x): {value:.2f}x"
            else:
                accepted[ticker_text] = value

        # Apply the same disclosed robust screen used for EV/EBITDA.  The
        # method remains eligible only when at least three peers survive.
        if len(accepted) >= 5:
            values = list(accepted.values())
            q1 = float(np.percentile(values, 25))
            q3 = float(np.percentile(values, 75))
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outliers = {
                ticker: value for ticker, value in accepted.items()
                if value < lower or value > upper
            }
            # With only five observations, remove at most one clear outlier.
            # Two flagged tails indicate genuine dispersion, not a clean
            # single-point anomaly, and must remain visible in the range.
            small_sample_safe = len(accepted) > 5 or len(outliers) <= 1
            if small_sample_safe and len(accepted) - len(outliers) >= 3:
                for ticker, value in outliers.items():
                    rejected[ticker] = (
                        f"IQR outlier: {value:.2f}x outside {lower:.2f}x-{upper:.2f}x"
                    )
                    del accepted[ticker]
        return accepted, rejected

    def add_applicability_notice(self, applicability: Dict) -> ValuationResult:
        """Add a non-numeric report notice when standard methods are inapplicable."""
        result = ValuationResult(
            method="Valuation Applicability Notice",
            target_price=0,
            low_estimate=0,
            high_estimate=0,
            assumptions={
                "Classification": applicability.get("classification"),
                "Reason": applicability.get("reason"),
                "Recommended Method": applicability.get("recommended_method"),
                "Matched Indicators": applicability.get("matched_indicators", []),
                "Method Decisions": applicability.get("methods", {}),
                "Validation Status": "METHOD CHANGE REQUIRED",
                "Validation Warnings": ["Standard EV/EBITDA and FCFF DCF were intentionally not run"],
            },
            confidence=0,
            description="Valuation method applicability gate",
            eligible_for_synthesis=False,
            method_fit_score=0.0,
            exclusion_reason=applicability.get("reason", ""),
        )
        self.valuation_results.append(result)
        return result

    def add_method_exclusion(self, method: str, decision: Dict) -> ValuationResult:
        """Record a zero-weight method decision without manufacturing a target."""
        reasons = decision.get("reasons") or ["Method evidence gate was not passed"]
        result = ValuationResult(
            method=f"{method} — Excluded",
            target_price=0,
            low_estimate=0,
            high_estimate=0,
            assumptions={
                "Method Status": "EXCLUDED",
                "Exclusion Reasons": reasons,
                "Diagnostics": decision.get("diagnostics", {}),
                "Validation Status": "NOT ELIGIBLE",
                "Validation Warnings": reasons,
            },
            confidence=0,
            description=f"{method} was excluded by the valuation-method policy",
            eligible_for_synthesis=False,
            method_fit_score=0.0,
            exclusion_reason="; ".join(reasons),
            weight_reason="Zero weight because the method failed its suitability or evidence gate.",
        )
        self.valuation_results.append(result)
        return result

    def _get_metric(self, metric: str, year: str = None) -> Optional[float]:
        """获取财务指标"""
        try:
            if 'analysis' in self.financial_data:
                df = self.financial_data['analysis']
                row = df[df['metrics'] == metric]
                if not row.empty:
                    if year:
                        val = row[year].iloc[0]
                    else:
                        # 获取最新年份
                        years = [c for c in df.columns if c.endswith('A') or c.endswith('E')]
                        if years:
                            val = row[years[-1]].iloc[0]
                        else:
                            return None
                    if isinstance(val, str):
                        val = val.replace('%', '').replace(',', '')
                    return float(val)
            return None
        except:
            return None

    def _select_ebitda_for_valuation(self, multiple_basis: str = "forward") -> Tuple[float, Optional[str], str]:
        """Select EBITDA on the same period basis as the valuation multiple.

        Current/trailing EV/EBITDA multiples must be paired with the latest
        actual EBITDA. Forward multiples use the first estimate after the
        latest actual year. If that estimate is unavailable, fall back to the
        latest actual EBITDA and disclose the fallback.
        """
        analysis_df = self.financial_data.get("analysis")
        if analysis_df is None or analysis_df.empty or "metrics" not in analysis_df.columns:
            fallback = self.financial_data.get("ebitda", 0)
            try:
                fallback = float(fallback)
            except (TypeError, ValueError):
                fallback = 0.0
            return fallback, None, "Financial-data EBITDA fallback"

        row = analysis_df[analysis_df["metrics"] == "EBITDA"]
        if row.empty:
            fallback = self.financial_data.get("ebitda", 0)
            try:
                fallback = float(fallback)
            except (TypeError, ValueError):
                fallback = 0.0
            return fallback, None, "Financial-data EBITDA fallback"

        def year_number(label: str) -> Optional[int]:
            try:
                return int(label[:-1])
            except (TypeError, ValueError):
                return None

        actual_periods = sorted(
            [c for c in analysis_df.columns if isinstance(c, str) and c.endswith("A") and year_number(c) is not None],
            key=year_number,
        )
        estimate_periods = sorted(
            [c for c in analysis_df.columns if isinstance(c, str) and c.endswith("E") and year_number(c) is not None],
            key=year_number,
        )
        latest_actual_year = year_number(actual_periods[-1]) if actual_periods else None

        if str(multiple_basis).lower() in {"trailing", "ltm", "current"}:
            for period in reversed(actual_periods):
                value = pd.to_numeric(pd.Series([row[period].iloc[0]]), errors="coerce").iloc[0]
                if pd.notna(value) and np.isfinite(float(value)) and float(value) > 0:
                    return float(value), period, "Latest actual EBITDA matched to trailing/current multiple"

        eligible_estimates = [
            period for period in estimate_periods
            if latest_actual_year is None or year_number(period) > latest_actual_year
        ]
        for period in eligible_estimates:
            value = pd.to_numeric(pd.Series([row[period].iloc[0]]), errors="coerce").iloc[0]
            if pd.notna(value) and np.isfinite(float(value)) and float(value) > 0:
                return float(value), period, "First forward EBITDA matched to forward multiple"

        for period in reversed(actual_periods):
            value = pd.to_numeric(pd.Series([row[period].iloc[0]]), errors="coerce").iloc[0]
            if pd.notna(value) and np.isfinite(float(value)) and float(value) > 0:
                return float(value), period, "Latest actual EBITDA"

        fallback = self.financial_data.get("ebitda", 0)
        try:
            fallback = float(fallback)
        except (TypeError, ValueError):
            fallback = 0.0
        return fallback, None, "Financial-data EBITDA fallback"

    def _clean_peer_ev_ebitda(self) -> Tuple[Dict[str, float], Dict[str, str]]:
        """Validate business- and period-comparable peer EV/EBITDA evidence."""
        target_ticker = str(
            self.financial_data.get("company_ticker")
            or self.financial_data.get("ticker")
            or self.financial_data.get("symbol")
            or ""
        ).upper()
        target_sector = str(self.financial_data.get("sector") or "").strip().lower()
        target_industry = str(self.financial_data.get("industry") or "").strip().lower()
        target_basis = str(
            self.financial_data.get("ev_ebitda_multiple_basis") or "trailing"
        ).strip().lower()
        target_basis_group = (
            "forward" if target_basis == "forward" else "trailing"
        )
        valid_candidates: Dict[str, float] = {}
        rejected: Dict[str, str] = {}

        for ticker, data in self.peer_data.items():
            ticker_text = str(ticker)
            if ticker_text in {"peer_ebitda_df", "peer_pe_df"}:
                continue
            if target_ticker and ticker_text.upper() == target_ticker:
                rejected[ticker_text] = "Target company excluded from peer set"
                continue
            if not isinstance(data, dict):
                rejected[ticker_text] = "Peer record is not a metric dictionary"
                continue

            peer_sector = str(data.get("sector") or "").strip().lower()
            peer_industry = str(data.get("industry") or "").strip().lower()
            if not target_sector and not target_industry:
                rejected[ticker_text] = "Target sector/industry evidence is missing"
                continue
            if not peer_sector and not peer_industry:
                rejected[ticker_text] = "Peer sector/industry evidence is missing"
                continue
            if target_sector and peer_sector and target_sector != peer_sector:
                rejected[ticker_text] = (
                    f"Sector mismatch: target '{target_sector}', peer '{peer_sector}'"
                )
                continue

            peer_basis = str(data.get("ev_ebitda_basis") or "trailing").strip().lower()
            peer_basis_group = "forward" if peer_basis == "forward" else "trailing"
            if peer_basis_group != target_basis_group:
                rejected[ticker_text] = (
                    f"Period mismatch: target basis is {target_basis_group}, "
                    f"peer basis is {peer_basis_group}"
                )
                continue

            raw_value = data.get("ev_ebitda")
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                rejected[ticker_text] = "Missing or non-numeric EV/EBITDA"
                continue
            if not np.isfinite(value):
                rejected[ticker_text] = "Non-finite EV/EBITDA"
                continue
            if value <= 0:
                rejected[ticker_text] = "Zero or negative EV/EBITDA"
                continue
            if value < 1.0 or value > 80.0:
                rejected[ticker_text] = f"Outside broad plausibility range (1.0x-80.0x): {value:.2f}x"
                continue
            valid_candidates[ticker_text] = value

        # Five observations are sufficient for a disclosed quartile screen,
        # provided the screen does not leave fewer than three usable peers.
        # This catches a single extreme observation without manufacturing a
        # peer set from only two or three starting values.
        if len(valid_candidates) >= 5:
            values = list(valid_candidates.values())
            q1 = float(np.percentile(values, 25))
            q3 = float(np.percentile(values, 75))
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outliers = {
                ticker: value for ticker, value in valid_candidates.items()
                if value < lower or value > upper
            }
            small_sample_safe = len(valid_candidates) > 5 or len(outliers) <= 1
            if small_sample_safe and len(valid_candidates) - len(outliers) >= 3:
                for ticker, value in outliers.items():
                    rejected[ticker] = (
                        f"IQR outlier: {value:.2f}x outside {lower:.2f}x-{upper:.2f}x"
                    )
                    del valid_candidates[ticker]

        return valid_candidates, rejected

    @staticmethod
    def _peer_count_quality(peer_count: int) -> float:
        """Score sample depth without pretending a small peer set is precise."""
        if peer_count >= 7:
            return 1.00
        if peer_count >= 5:
            return 0.90
        if peer_count == 4:
            return 0.75
        if peer_count == 3:
            return 0.60
        return 0.0

    @staticmethod
    def _dispersion_quality(coefficient_of_variation: float) -> float:
        """Translate peer dispersion into an explicit evidence-quality score."""
        if coefficient_of_variation <= 0.15:
            return 1.00
        if coefficient_of_variation <= 0.25:
            return 0.85
        if coefficient_of_variation <= 0.35:
            return 0.65
        if coefficient_of_variation <= 0.50:
            return 0.35
        return 0.0

    def _industry_match_quality(self, accepted_tickers: List[str]) -> float:
        """Score label-based comparability without treating labels as proof.

        Vendor industry labels are useful screens, but they cannot distinguish
        product mix, geography, or business model.  Consequently an unreviewed
        exact-label peer set is capped at 90% rather than receiving perfect
        comparability evidence.
        """
        if not accepted_tickers:
            return 0.0
        target_industry = str(self.financial_data.get("industry") or "").strip().lower()
        if not target_industry:
            return 0.60
        exact_matches = 0
        evidenced = 0
        for ticker in accepted_tickers:
            peer = self.peer_data.get(ticker, {})
            if not isinstance(peer, dict):
                continue
            peer_industry = str(peer.get("industry") or "").strip().lower()
            if peer_industry:
                evidenced += 1
                if peer_industry == target_industry:
                    exact_matches += 1
        if evidenced == 0:
            return 0.60
        exact_share = exact_matches / evidenced
        return 0.60 + 0.20 * exact_share

    def _resolve_net_debt(self) -> Tuple[Optional[float], str]:
        """Resolve an enterprise-to-equity bridge from auditable components.

        Vendor ``Net Debt`` fields can exclude short-term liquid investments or
        use an opaque cash definition.  When gross debt and cash plus short-term
        investments are available, derive net debt from those components.  A
        direct vendor field remains a fallback when the bridge components are
        unavailable.
        """
        direct_net_debt = self.financial_data.get("net_debt")
        try:
            direct_net_debt = float(direct_net_debt)
            if not np.isfinite(direct_net_debt):
                direct_net_debt = None
        except (TypeError, ValueError):
            direct_net_debt = None

        total_debt = self.financial_data.get("total_debt")
        cash = self.financial_data.get("cash_and_equivalents")
        try:
            total_debt = float(total_debt)
            cash = float(cash)
            if np.isfinite(total_debt) and np.isfinite(cash):
                derived_net_debt = total_debt - cash
                source = "Derived as gross debt less cash and short-term investments"
                if direct_net_debt is not None:
                    difference = abs(direct_net_debt - derived_net_debt)
                    tolerance = max(abs(total_debt) * 0.05, 1.0)
                    if difference > tolerance:
                        source += (
                            f"; vendor net debt rejected because it differed by "
                            f"{difference:,.0f} (more than 5% of gross debt)"
                        )
                    else:
                        source += "; reconciled to the vendor net-debt field"
                return derived_net_debt, source
        except (TypeError, ValueError):
            pass

        if direct_net_debt is not None:
            return direct_net_debt, "Vendor-reported net debt; bridge components unavailable"

        return None, "Net debt unavailable"

    def _calculate_market_beta(
        self,
        ticker: str,
        benchmark: str = "^NSEI",
        period: str = "3y",
        interval: str = "1wk",
        minimum_observations: int = 52,
    ) -> Tuple[Optional[float], int, str]:
        """Calculate levered beta from aligned weekly company and NIFTY 50 returns."""
        try:
            company_history = yf.Ticker(ticker).history(
                period=period, interval=interval, auto_adjust=True
            )
            benchmark_history = yf.Ticker(benchmark).history(
                period=period, interval=interval, auto_adjust=True
            )

            if company_history.empty or benchmark_history.empty:
                return None, 0, "Yahoo Finance price history unavailable"

            prices = pd.concat(
                [
                    company_history["Close"].rename("company"),
                    benchmark_history["Close"].rename("benchmark"),
                ],
                axis=1,
                join="inner",
            ).dropna()
            returns = prices.pct_change().replace([np.inf, -np.inf], np.nan).dropna()

            if len(returns) < minimum_observations:
                return None, len(returns), "Insufficient aligned weekly observations"

            # Winsorize only the extreme 1% tails to reduce one-off price anomalies.
            for column in returns.columns:
                lower = returns[column].quantile(0.01)
                upper = returns[column].quantile(0.99)
                returns[column] = returns[column].clip(lower=lower, upper=upper)

            benchmark_variance = returns["benchmark"].var(ddof=1)
            if not benchmark_variance or not np.isfinite(benchmark_variance):
                return None, len(returns), "Benchmark variance unavailable"

            beta = returns["company"].cov(returns["benchmark"]) / benchmark_variance
            if not np.isfinite(beta):
                return None, len(returns), "Calculated beta is not finite"

            # Broad validation boundary; the unbounded beta is not silently accepted.
            beta = float(np.clip(beta, 0.25, 2.50))
            return beta, len(returns), f"Calculated from {period} weekly returns vs {benchmark}"
        except Exception as exc:
            logger.warning(f"Could not calculate market beta for {ticker}: {exc}")
            return None, 0, f"Beta calculation failed: {exc}"

    def _calculate_historical_market_erp(
        self,
        annual_risk_free_rate: float,
        market_ticker: str = "^NSEI",
        period: str = "12y",
        minimum_observations: int = 120,
    ) -> Tuple[Optional[float], Dict]:
        """Estimate ERP from annualized monthly NIFTY excess returns.

        The arithmetic annualized excess return is the CAPM input. Geometric
        excess return, median excess return, and volatility are diagnostics.
        Yahoo's ^NSEI history is a price-index proxy; the source is disclosed so
        it is not represented as an official NIFTY 50 TRI series.
        """
        diagnostics = {
            "market_ticker": market_ticker,
            "period": period,
            "observations": 0,
            "geometric_erp": None,
            "median_erp": None,
            "annualized_volatility": None,
            "source": f"Yahoo Finance {market_ticker} monthly price-index history",
        }
        try:
            history = yf.Ticker(market_ticker).history(
                period=period,
                interval="1mo",
                auto_adjust=True,
            )
            if history.empty or "Close" not in history.columns:
                diagnostics["error"] = "Market price history unavailable"
                return None, diagnostics

            monthly_returns = (
                pd.to_numeric(history["Close"], errors="coerce")
                .dropna()
                .pct_change()
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            diagnostics["observations"] = int(len(monthly_returns))
            if len(monthly_returns) < minimum_observations:
                diagnostics["error"] = "Insufficient monthly observations"
                return None, diagnostics

            # Limit only one-off data anomalies; keep genuine market drawdowns.
            lower = monthly_returns.quantile(0.005)
            upper = monthly_returns.quantile(0.995)
            monthly_returns = monthly_returns.clip(lower=lower, upper=upper)

            monthly_rf = (1 + annual_risk_free_rate) ** (1 / 12) - 1
            monthly_excess = monthly_returns - monthly_rf
            arithmetic_erp = float(monthly_excess.mean() * 12)
            annualized_market_return = float(
                (1 + monthly_returns).prod() ** (12 / len(monthly_returns)) - 1
            )
            geometric_erp = annualized_market_return - annual_risk_free_rate
            median_erp = float(monthly_excess.median() * 12)
            annualized_volatility = float(monthly_returns.std(ddof=1) * np.sqrt(12))

            diagnostics.update({
                "arithmetic_erp": arithmetic_erp,
                "geometric_erp": geometric_erp,
                "median_erp": median_erp,
                "annualized_volatility": annualized_volatility,
                "monthly_risk_free_rate": monthly_rf,
            })

            # Reject an economically implausible historical estimate rather
            # than silently allowing it to dominate CAPM.
            if not np.isfinite(arithmetic_erp) or not 0.0 < arithmetic_erp < 0.15:
                diagnostics["error"] = "Historical ERP outside validation range"
                return None, diagnostics

            return arithmetic_erp, diagnostics
        except Exception as exc:
            diagnostics["error"] = f"Historical ERP calculation failed: {exc}"
            logger.warning(diagnostics["error"])
            return None, diagnostics

    def calculate_ev_ebitda_valuation(self, target_multiple: float = None) -> ValuationResult:
        """
        计算EV/EBITDA估值

        Args:
            target_multiple: 目标倍数（默认使用历史平均）

        Returns:
            估值结果
        """
        logger.info("Calculating EV/EBITDA valuation...")

        decision = self.assess_valuation_applicability()["methods"]["EV/EBITDA"]
        if not decision["eligible"]:
            return self.add_method_exclusion("EV/EBITDA", decision)

        multiple_basis = str(
            self.financial_data.get("ev_ebitda_multiple_basis", "trailing")
        ).lower()
        if multiple_basis not in {"trailing", "ltm", "current", "forward"}:
            multiple_basis = "trailing"
        multiple_basis_source = self.financial_data.get(
            "ev_ebitda_multiple_basis_source",
            "Conservative default: current/trailing EV/EBITDA",
        )

        # Match EBITDA to the period represented by the multiple.
        ebitda, ebitda_period, ebitda_source = self._select_ebitda_for_valuation(multiple_basis)

        # Company historical multiples are retained only as diagnostics. The
        # live cross-sectional valuation is anchored exclusively to comparable
        # peers; if that evidence is inadequate, the applicability gate
        # excludes the method instead of manufacturing a sector fallback.
        key_metrics = self.financial_data.get('key_metrics', pd.DataFrame())
        multiple_source = "User override" if target_multiple is not None else None
        historical_multiples = []
        peer_multiples = []
        target_ticker = (
            self.financial_data.get('company_ticker')
            or self.financial_data.get('ticker')
            or self.financial_data.get('symbol')
        )

        if isinstance(key_metrics, pd.DataFrame) and not key_metrics.empty and 'enterpriseValueOverEBITDA' in key_metrics.columns:
            historical_multiples = [
                float(x) for x in pd.to_numeric(key_metrics['enterpriseValueOverEBITDA'], errors='coerce').dropna().tolist()
                if np.isfinite(float(x)) and float(x) > 0
            ]

        accepted_peer_map, rejected_peer_map = self._clean_peer_ev_ebitda()
        peer_multiples = list(accepted_peer_map.values())

        def _clean_multiples(values):
            values = [float(v) for v in values if v is not None and np.isfinite(v) and v > 0]
            if len(values) < 4:
                return values
            q1 = float(np.percentile(values, 25))
            q3 = float(np.percentile(values, 75))
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            return [v for v in values if lower <= v <= upper]

        def _peer_quality_ok(values):
            values = [float(v) for v in values if v is not None and np.isfinite(v) and v > 0]

            # A focused Indian peer set often contains only three genuinely
            # comparable listed companies. Accept three when dispersion is
            # controlled, and disclose the limited sample separately.
            if len(values) < 3:
                return False

            mean_val = float(np.mean(values))
            if mean_val <= 0:
                return False

            cv = float(np.std(values)) / mean_val
            return cv <= 0.50

        clean_hist_multiples = _clean_multiples(historical_multiples)
        clean_peer_multiples = peer_multiples
        peer_quality_ok = _peer_quality_ok(clean_peer_multiples)
        print("DEBUG PEER SELECTION")
        print("Raw peer multiples:", peer_multiples)
        print("Clean peer multiples:", clean_peer_multiples)
        print("Accepted peers:", accepted_peer_map)
        print("Rejected peers:", rejected_peer_map)
        print("Peer quality accepted:", peer_quality_ok)
        print("Historical multiples:", clean_hist_multiples)

        sector_default_multiples = {
            'technology': 18.0,
            'it': 18.0,
            'consumer': 20.0,
            'consumer staples': 18.0,
            'consumer discretionary': 16.0,
            'energy': 6.0,
            'oil & gas': 6.0,
            'utilities': 8.0,
            'materials': 7.0,
            'metals': 5.0,
            'industrials': 12.0,
            'healthcare': 16.0,
            'pharmaceuticals': 16.0,
            'telecom': 10.0,
            'real estate': 10.0,
        }

        sector_name = str(
            self.financial_data.get('sector')
            or self.financial_data.get('industry')
            or ''
        ).lower()

        sector_fallback_multiple = 12.0
        for key, value in sector_default_multiples.items():
            if key in sector_name:
                sector_fallback_multiple = value
                break

        # Diversified conglomerates such as Reliance should not automatically
        # inherit pure Oil & Gas sector multiples. Override to an industrial/
        # conglomerate-style fallback if the business mix is diversified.
        company_name = str(
            self.financial_data.get('company_name')
            or self.financial_data.get('company_name_full')
            or self.financial_data.get('name')
            or ''
        ).lower()
        business_summary = str(
            self.financial_data.get('long_business_summary')
            or self.financial_data.get('company_overview')
            or self.financial_data.get('business_summary')
            or ''
        ).lower()

        # Require explicit diversified-company language. A normal operating
        # company may mention retail, telecom or digital as customer verticals
        # without owning separate businesses that require SOTP.
        diversified_keywords = [
            'conglomerate',
            'diversified company',
            'diversified business',
            'diversified operations',
        ]

        is_diversified = any(k in sector_name for k in ['conglomerate', 'diversified']) or any(
            k in business_summary for k in diversified_keywords
        )

        peer_median_multiple = float(np.median(clean_peer_multiples)) if clean_peer_multiples else None

        if is_diversified and sector_fallback_multiple < 10.0:
            sector_fallback_multiple = 12.0

        # Diversification is disclosed and handled as a separate adjustment;
        # it should not automatically discard an otherwise valid peer anchor.
        peer_anchor_accepted = peer_quality_ok

        historical_median = float(np.median(clean_hist_multiples)) if clean_hist_multiples else None
        peer_count = len(clean_peer_multiples)
        peer_weight = 1.0
        history_weight = 0.0
        if target_multiple is None:
            target_multiple = peer_median_multiple
            multiple_source = f'Median of {peer_count} business- and period-matched peer EV/EBITDA observations'
        else:
            multiple_source = 'Explicit analyst override; peer evidence retained for range and diagnostics'

        low_multiple = float(np.percentile(clean_peer_multiples, 25))
        high_multiple = float(np.percentile(clean_peer_multiples, 75))
        range_source = 'Accepted peer 25th/75th percentile'

        # Leverage belongs only in the enterprise-to-equity bridge below.
        # Applying a leverage discount to the multiple and then subtracting net
        # debt would count the balance sheet twice.
        unadjusted_target_multiple = target_multiple
        unadjusted_low_multiple = low_multiple
        unadjusted_high_multiple = high_multiple
        adjustment_components = {}
        net_debt_for_adjustment, net_debt_source = self._resolve_net_debt()
        net_debt_to_ebitda = (
            float(net_debt_for_adjustment) / float(ebitda)
            if net_debt_for_adjustment is not None and ebitda > 0 else None
        )
        total_multiple_adjustment = 0.0
        multiple_adjustment_factor = 1.0

        # 计算企业价值
        ev = ebitda * target_multiple
        print("DEBUG EV/EBITDA")
        print("EBITDA:", ebitda)
        print("Target multiple:", target_multiple)
        print("EV:", ev)
        print("Shares outstanding:", self.shares_outstanding)

        # Enterprise-to-equity bridge requires actual or derived net debt.
        net_debt, net_debt_source = self._resolve_net_debt()
        if net_debt is None or not self.shares_outstanding or self.shares_outstanding <= 0:
            missing_items = []
            if net_debt is None:
                missing_items.append("net debt")
            if not self.shares_outstanding or self.shares_outstanding <= 0:
                missing_items.append("diluted shares outstanding")
            result = ValuationResult(
                method='EV/EBITDA',
                target_price=0,
                low_estimate=0,
                high_estimate=0,
                assumptions={
                    'Error': f"Equity bridge unavailable: {', '.join(missing_items)}",
                    'Enterprise Value': ev,
                    'Net Debt Source': net_debt_source,
                },
                confidence=0,
                description="EV/EBITDA enterprise value calculated, but equity bridge inputs are incomplete",
                eligible_for_synthesis=False,
                method_fit_score=0.0,
                exclusion_reason=f"Equity bridge unavailable: {', '.join(missing_items)}",
                weight_reason="Zero weight because the enterprise-to-equity bridge is incomplete.",
            )
            self.valuation_results.append(result)
            return result

        equity_value = ev - net_debt
        low_enterprise_value = ebitda * low_multiple
        high_enterprise_value = ebitda * high_multiple
        low_equity_value = low_enterprise_value - net_debt
        high_equity_value = high_enterprise_value - net_debt

        # 计算每股价值
        if self.shares_outstanding > 0:
            target_price = equity_value / self.shares_outstanding
            low_price = low_equity_value / self.shares_outstanding
            high_price = high_equity_value / self.shares_outstanding
        else:
            target_price = low_price = high_price = 0

        validation_warnings = []
        expected_suffix = "E" if multiple_basis == "forward" else "A"
        period_alignment_status = (
            "MATCHED" if ebitda_period and ebitda_period.endswith(expected_suffix) else "REVIEW"
        )
        if period_alignment_status != "MATCHED":
            validation_warnings.append(
                f"Multiple basis is {multiple_basis}, but selected EBITDA period is {ebitda_period or 'unavailable'}"
            )
        if len(clean_peer_multiples) < 5:
            validation_warnings.append(
                f"Limited peer set: {len(clean_peer_multiples)} accepted peers; valuation is directional"
            )
        if peer_anchor_accepted and len(clean_peer_multiples) < 5:
            validation_warnings.append("Small peer set after validation/outlier screening; confidence reduced")
        if low_multiple > target_multiple or target_multiple > high_multiple:
            validation_warnings.append("Multiple range ordering failed")
        if low_price > target_price or target_price > high_price:
            validation_warnings.append("Target-price range ordering failed")
        if equity_value <= 0:
            validation_warnings.append("Enterprise value does not cover net debt")
        if self.current_price and self.current_price > 0 and target_price > 0:
            target_to_current = target_price / self.current_price
            if target_to_current < 0.25 or target_to_current > 4.0:
                validation_warnings.append(
                    f"Target/current price ratio of {target_to_current:.2f}x is outside the broad sanity range"
                )

        fatal_warnings = {
            "Multiple range ordering failed",
            "Target-price range ordering failed",
            "Enterprise value does not cover net debt",
        }
        validation_failed = period_alignment_status != "MATCHED" or any(
            warning in fatal_warnings for warning in validation_warnings
        )
        validation_status = "FAIL" if validation_failed else "PASS"

        mean_multiple = float(np.mean(clean_peer_multiples))
        peer_cv = float(np.std(clean_peer_multiples, ddof=0) / mean_multiple)
        exact_industry_matches = sum(
            1 for ticker in accepted_peer_map
            if str(self.peer_data.get(ticker, {}).get("industry") or "").strip().lower()
            == str(self.financial_data.get("industry") or "").strip().lower()
        )
        weight_factors = {
            "peer_sample_depth": self._peer_count_quality(peer_count),
            "peer_dispersion": self._dispersion_quality(peer_cv),
            "business_comparability": self._industry_match_quality(list(accepted_peer_map)),
            "period_alignment": 1.0 if period_alignment_status == "MATCHED" else 0.0,
            "enterprise_to_equity_bridge": 1.0,
            "analyst_override_independence": 1.0 if target_multiple == peer_median_multiple else 0.65,
        }
        factor_weights = {
            "peer_sample_depth": 0.20,
            "peer_dispersion": 0.35,
            "business_comparability": 0.25,
            "period_alignment": 0.10,
            "enterprise_to_equity_bridge": 0.07,
            "analyst_override_independence": 0.03,
        }
        valuation_confidence = sum(
            weight_factors[key] * factor_weights[key] for key in factor_weights
        )
        if validation_failed:
            valuation_confidence = 0.0
        weight_reason = (
            f"Evidence quality {valuation_confidence:.0%}: {peer_count} accepted peers, "
            f"peer dispersion CV {peer_cv:.2f}, {exact_industry_matches}/{peer_count} exact "
            f"industry matches, {period_alignment_status.lower()} EBITDA/multiple period, "
            "and a complete net-debt/diluted-share bridge."
        )

        result = ValuationResult(
            method='EV/EBITDA',
            target_price=max(target_price, 0),
            low_estimate=max(low_price, 0),
            high_estimate=max(high_price, 0),
            assumptions={
                'EBITDA': ebitda,
                'EBITDA Period': ebitda_period or 'N/A',
                'EBITDA Source': ebitda_source,
                'Multiple Basis': multiple_basis,
                'Multiple Basis Source': multiple_basis_source,
                'Period Alignment Status': period_alignment_status,
                'Target Multiple': target_multiple,
                'Unadjusted Peer Median': unadjusted_target_multiple,
                'Unadjusted Low Multiple': unadjusted_low_multiple,
                'Unadjusted High Multiple': unadjusted_high_multiple,
                'Multiple Adjustment Factor': multiple_adjustment_factor,
                'Total Multiple Adjustment': total_multiple_adjustment,
                'Adjustment Components': adjustment_components,
                'Peer Anchor Weight': peer_weight if peer_weight is not None else 'N/A',
                'Historical Anchor Weight': history_weight if history_weight is not None else 'N/A',
                'Net Debt / Selected EBITDA': net_debt_to_ebitda if net_debt_to_ebitda is not None else 'N/A',
                'Multiple Source': multiple_source,
                'Low Multiple': low_multiple,
                'High Multiple': high_multiple,
                'Range Source': range_source,
                'Peer Quality Accepted': peer_anchor_accepted,
                'Peer Dispersion CV': peer_cv,
                'Exact Industry Matches': f'{exact_industry_matches}/{peer_count}',
                'Historical Multiples Available': len(clean_hist_multiples),
                'Historical Multiple Use': 'Diagnostic only; zero target-price weight',
                'Peer Multiples Available': len(clean_peer_multiples),
                'Accepted Peer Multiples': accepted_peer_map,
                'Rejected Peers': rejected_peer_map,
                'Sector Fallback Multiple': 'Not used; method is excluded when peer evidence fails',
                'Diversified Business Override': is_diversified,
                'Target Company Excluded From Peers': str(target_ticker) in rejected_peer_map,
                'Net Debt Used': net_debt
                ,'Net Debt Source': net_debt_source
                ,'Enterprise Value': ev
                ,'Equity Value': equity_value
                ,'Diluted Shares Outstanding': self.shares_outstanding
                ,'Low Enterprise Value': low_enterprise_value
                ,'High Enterprise Value': high_enterprise_value
                ,'Low Equity Value': low_equity_value
                ,'High Equity Value': high_equity_value
                ,'Calculated Target Price': target_price
                ,'Validation Status': validation_status
                ,'Validation Warnings': validation_warnings if validation_warnings else ['None']
            },
            confidence=valuation_confidence,
            description=f"Period-matched EBITDA valued at the {target_multiple:.1f}x comparable-peer median",
            eligible_for_synthesis=not validation_failed,
            method_fit_score=decision.get("fit_score", 0.0) if not validation_failed else 0.0,
            exclusion_reason=(
                "; ".join(validation_warnings) if validation_failed else ""
            ),
            weight_reason=weight_reason,
            weight_factors=weight_factors,
        )

        self.valuation_results.append(result)
        logger.info(f"✅ EV/EBITDA valuation: ₹{target_price:.2f}")
        return result

    def calculate_pe_valuation(self) -> ValuationResult:
        """Calculate a same-basis forward P/E peer valuation.

        The method intentionally has no sector fallback. If forward EPS or a
        credible peer set is unavailable, the method records a zero-weight
        exclusion instead of producing a number.
        """
        logger.info("Calculating forward P/E valuation...")
        decision = self.assess_valuation_applicability()["methods"]["P/E"]
        if not decision["eligible"]:
            return self.add_method_exclusion("P/E", decision)

        model_eps = self._calculate_model_forward_eps()
        forward_eps = self._positive_float(model_eps.get("forward_eps"))
        accepted, rejected = self._clean_peer_forward_pe()
        multiples = list(accepted.values())
        target_multiple = float(np.median(multiples))
        low_multiple = float(np.percentile(multiples, 25))
        high_multiple = float(np.percentile(multiples, 75))
        target_price = forward_eps * target_multiple
        low_price = forward_eps * low_multiple
        high_price = forward_eps * high_multiple
        mean_multiple = float(np.mean(multiples))
        peer_cv = float(np.std(multiples, ddof=0) / mean_multiple) if mean_multiple > 0 else 1.0
        peer_count = len(multiples)
        income_history = self.financial_data.get("wacc_income_statement")
        eps_history_observations = (
            min(len(income_history), 3)
            if isinstance(income_history, pd.DataFrame) else 0
        )
        eps_history_quality = {0: 0.0, 1: 0.50, 2: 0.75}.get(
            eps_history_observations, 1.0
        )
        exact_industry_matches = sum(
            1 for ticker in accepted
            if str(self.peer_data.get(ticker, {}).get("industry") or "").strip().lower()
            == str(self.financial_data.get("industry") or "").strip().lower()
        )
        weight_factors = {
            "peer_sample_depth": self._peer_count_quality(peer_count),
            "peer_dispersion": self._dispersion_quality(peer_cv),
            "business_comparability": self._industry_match_quality(list(accepted)),
            "model_eps_bridge": eps_history_quality,
            "forward_period_alignment": 1.0,
        }
        factor_weights = {
            "peer_sample_depth": 0.20,
            "peer_dispersion": 0.35,
            "business_comparability": 0.25,
            "model_eps_bridge": 0.15,
            "forward_period_alignment": 0.05,
        }
        quality = sum(weight_factors[key] * factor_weights[key] for key in factor_weights)
        weight_reason = (
            f"Evidence quality {quality:.0%}: {peer_count} accepted forward P/E peers, "
            f"peer dispersion CV {peer_cv:.2f}, {exact_industry_matches}/{peer_count} exact "
            f"industry matches, {eps_history_observations} years of EPS-bridge history, "
            "and matched one-year-forward earnings/multiples."
        )
        warnings = []
        if peer_count < 5:
            warnings.append(f"Limited peer set: {peer_count} accepted forward P/E observations")
        if peer_cv > 0.35:
            warnings.append(f"Forward P/E peer dispersion is elevated (CV {peer_cv:.2f})")

        result = ValuationResult(
            method="P/E",
            target_price=target_price,
            low_estimate=low_price,
            high_estimate=high_price,
            assumptions={
                "EPS Basis": model_eps.get("source"),
                "Forecast Period": model_eps.get("forecast_period"),
                "Forward EPS": forward_eps,
                "Forecast Revenue": model_eps.get("forecast_revenue"),
                "Forecast EBITDA": model_eps.get("forecast_ebitda"),
                "Forecast D&A": model_eps.get("forecast_da"),
                "Forecast EBIT": model_eps.get("forecast_ebit"),
                "Forecast Below-EBIT Items": model_eps.get("forecast_below_ebit"),
                "Forecast Pretax Income": model_eps.get("forecast_pretax_income"),
                "Effective Tax Rate": model_eps.get("tax_rate"),
                "Forecast Consolidated Net Income": model_eps.get("forecast_consolidated_net_income"),
                "Minority Interest Adjustment": model_eps.get("minority_interest_adjustment"),
                "Forecast Net Income": model_eps.get("forecast_net_income"),
                "Diluted Shares": model_eps.get("diluted_shares"),
                "D&A / Revenue": model_eps.get("da_to_revenue"),
                "Below-EBIT / Revenue": model_eps.get("below_ebit_to_revenue"),
                "Target Multiple": target_multiple,
                "Low Multiple": low_multiple,
                "High Multiple": high_multiple,
                "Multiple Basis": "Forward P/E",
                "Multiple Source": f"Median of {len(multiples)} accepted forward P/E peers",
                "Accepted Peer Multiples": accepted,
                "Rejected Peers": rejected,
                "Peer Dispersion CV": peer_cv,
                "Exact Industry Matches": f"{exact_industry_matches}/{peer_count}",
                "EPS Bridge History": f"{eps_history_observations} years",
                "Validation Status": "PASS",
                "Validation Warnings": [*model_eps.get("warnings", []), *warnings] or ["None"],
            },
            confidence=quality,
            description=f"Forward EPS valued at the {target_multiple:.1f}x peer median",
            eligible_for_synthesis=True,
            method_fit_score=decision.get("fit_score", 0.0),
            weight_reason=weight_reason,
            weight_factors=weight_factors,
        )
        self.valuation_results.append(result)
        logger.info(f"✅ P/E valuation: ₹{target_price:.2f}")
        return result

    def calculate_sotp_valuation(self, fallback_result: ValuationResult = None) -> ValuationResult:
        """Backward-compatible disabled entry point for the deferred SOTP model."""
        decision = {
            "eligible": False,
            "fit_score": 0.0,
            "reasons": [
                "SOTP is intentionally disabled until audited segment revenue, EBITDA, and segment-specific multiple evidence are available"
            ],
        }
        if not decision["eligible"]:
            return self.add_method_exclusion("SOTP", decision)
        segment_payload = self.financial_data.get("segment_data") or {}
        segments = segment_payload.get("segments", []) if isinstance(segment_payload, dict) else []

        sector_margins = {
            "energy": 0.15, "oil & gas": 0.18, "refining": 0.10,
            "petrochemicals": 0.14, "retail": 0.08, "telecom": 0.38,
            "digital": 0.35, "technology": 0.24, "consumer": 0.15,
            "industrials": 0.16, "new energy": 0.12, "other": 0.12,
        }
        sector_multiples = {
            "energy": 6.0, "oil & gas": 6.0, "refining": 5.5,
            "petrochemicals": 6.5, "retail": 16.0, "telecom": 10.0,
            "digital": 14.0, "technology": 18.0, "consumer": 16.0,
            "industrials": 12.0, "new energy": 12.0, "other": 10.0,
        }

        def _positive_number(value):
            try:
                value = float(value)
                return value if np.isfinite(value) and value > 0 else None
            except (TypeError, ValueError):
                return None

        def _sector_value(mapping, sector, default):
            sector = str(sector or "other").lower()
            for key, value in mapping.items():
                if key in sector:
                    return value
            return default

        prepared = []
        warnings = []
        used_revenue_fallback = False
        for raw_segment in segments:
            if not isinstance(raw_segment, dict):
                continue
            name = str(raw_segment.get("name") or "Unnamed segment")
            sector = str(raw_segment.get("sector") or name)
            revenue = _positive_number(raw_segment.get("revenue"))
            ebitda = _positive_number(raw_segment.get("ebitda"))
            margin = _positive_number(raw_segment.get("ebitda_margin"))
            if margin is not None and margin > 1:
                margin /= 100
            if ebitda is not None:
                ebitda_source = "Reported segment EBITDA"
            else:
                warnings.append(f"{name}: omitted because reported segment EBITDA is unavailable")
                continue

            multiple = _positive_number(raw_segment.get("peer_multiple") or raw_segment.get("multiple"))
            if multiple is None or not 1.0 <= multiple <= 50.0:
                warnings.append(f"{name}: omitted because a supportable segment multiple is unavailable")
                continue
            else:
                multiple_source = "Segment peer/input multiple"

            prepared.append({
                "name": name, "sector": sector, "raw_ebitda": ebitda,
                "ebitda_source": ebitda_source, "multiple": multiple,
                "multiple_source": multiple_source,
            })

        if len(prepared) < 2:
            return self.add_method_exclusion("SOTP", {
                "reasons": ["Fewer than two segments retain reported EBITDA and a supportable multiple"],
                "diagnostics": {"segment_warnings": warnings},
            })

        consolidated_ebitda, _, _ = self._select_ebitda_for_valuation("trailing")
        consolidated_ebitda = _positive_number(consolidated_ebitda)
        raw_total_ebitda = sum(item["raw_ebitda"] for item in prepared)
        normalization_factor = (
            consolidated_ebitda / raw_total_ebitda
            if consolidated_ebitda is not None and raw_total_ebitda > 0 else 1.0
        )

        total_ev = low_ev = high_ev = 0.0
        segment_values = []
        for item in prepared:
            normalized_ebitda = item["raw_ebitda"] * normalization_factor
            segment_ev = normalized_ebitda * item["multiple"]
            total_ev += segment_ev
            low_ev += normalized_ebitda * item["multiple"] * 0.90
            high_ev += normalized_ebitda * item["multiple"] * 1.10
            segment_values.append({
                "Segment": item["name"], "Sector": item["sector"],
                "Normalized EBITDA": normalized_ebitda,
                "EBITDA Source": item["ebitda_source"],
                "Multiple": item["multiple"], "Multiple Source": item["multiple_source"],
                "Enterprise Value": segment_ev,
            })

        net_debt, net_debt_source = self._resolve_net_debt()
        if net_debt is None or not self.shares_outstanding or self.shares_outstanding <= 0:
            return self.add_method_exclusion("SOTP", {
                "reasons": ["Net debt or diluted shares outstanding are unavailable"],
            })

        equity_value = total_ev - net_debt
        low_equity_value = low_ev - net_debt
        high_equity_value = high_ev - net_debt
        target_price = max(equity_value / self.shares_outstanding, 0)
        low_price = max(low_equity_value / self.shares_outstanding, 0)
        high_price = max(high_equity_value / self.shares_outstanding, 0)
        if used_revenue_fallback:
            warnings.append("One or more segment EBITDA values use normalized revenue-based fallback margins")

        result = ValuationResult(
            method="SOTP",
            target_price=target_price,
            low_estimate=low_price,
            high_estimate=high_price,
            assumptions={
                "SOTP Status": "FULL",
                "SOTP Data Source": segment_payload.get("source", "Segment-data file"),
                "Segments Valued": len(segment_values),
                "Segment Valuation Detail": segment_values,
                "Consolidated EBITDA": consolidated_ebitda or raw_total_ebitda,
                "Raw Segment EBITDA Total": raw_total_ebitda,
                "EBITDA Normalization Factor": normalization_factor,
                "Enterprise Value": total_ev,
                "Net Debt Used": net_debt,
                "Net Debt Source": net_debt_source,
                "Equity Value": equity_value,
                "Diluted Shares Outstanding": self.shares_outstanding,
                "Validation Status": "PASS",
                "Validation Warnings": warnings if warnings else ['None'],
            },
            confidence=0.75,
            description="Sum-of-the-parts valuation with segment EBITDA reconciled to consolidated EBITDA",
            eligible_for_synthesis=True,
            method_fit_score=decision.get("fit_score", 0.0),
        )
        self.valuation_results.append(result)
        logger.info(f"✅ {result.method} valuation: ₹{target_price:.2f}")
        return result

    def calculate_peer_comparison_valuation(self) -> ValuationResult:
        """
        Dynamic peer comparison valuation.

        Logic:
        - Use EV/EBITDA for normal operating companies.
        - Clean peer multiples using IQR outlier filtering.
        - Base multiple = median cleaned peer multiple.
        - Bear/base/bull range = 25th percentile / median / 75th percentile.
        - Apply a quality premium/discount using growth, margin, and leverage scores.
        - Allow both premium and discount, capped between 0.75x and 1.25x.
        """
        logger.info("Calculating peer comparison valuation...")

        if not self.peer_data:
            logger.warning("No peer data available")
            return ValuationResult(method='Peer Comparison', target_price=0, low_estimate=0, high_estimate=0, confidence=0)

        def _safe_float(value, default=None):
            try:
                if value is None or pd.isna(value):
                    return default
                if isinstance(value, str):
                    value = value.replace("₹", "").replace(",", "").replace("%", "").replace("x", "").strip()
                value = float(value)
                if not np.isfinite(value):
                    return default
                return value
            except Exception:
                return default

        def _clamp(value, low, high):
            return max(low, min(high, float(value)))

        def _iqr_clean(values: List[float]) -> List[float]:
            values = [float(v) for v in values if v is not None and np.isfinite(v) and v > 0]
            if len(values) < 4:
                return values
            q1 = float(np.percentile(values, 25))
            q3 = float(np.percentile(values, 75))
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            return [v for v in values if lower <= v <= upper]

        def _series_metric(metric_name: str) -> pd.Series:
            analysis_df = self.financial_data.get('analysis')
            if analysis_df is None or analysis_df.empty or 'metrics' not in analysis_df.columns:
                return pd.Series(dtype='float64')
            row = analysis_df[analysis_df['metrics'] == metric_name]
            if row.empty:
                return pd.Series(dtype='float64')
            year_cols = sorted(
                [c for c in analysis_df.columns if isinstance(c, str) and (c.endswith('A') or c.endswith('E'))],
                key=lambda x: int(x.replace('A', '').replace('E', ''))
            )
            values = {}
            for year in year_cols:
                val = _safe_float(row[year].iloc[0])
                if val is not None:
                    values[year] = val
            return pd.Series(values, dtype='float64')

        def _cagr(series: pd.Series, max_years: int = 3):
            series = series.dropna()
            if len(series) < 2:
                return None
            if len(series) > max_years + 1:
                series = series.iloc[-(max_years + 1):]
            start = float(series.iloc[0])
            end = float(series.iloc[-1])
            periods = len(series) - 1
            if start <= 0 or end <= 0 or periods <= 0:
                return None
            return (end / start) ** (1 / periods) - 1

        target_ticker = self.financial_data.get("company_ticker")

        # 1. Use the same disclosed peer cleaning as the primary EV/EBITDA method.
        accepted_peer_map, rejected_peer_map = self._clean_peer_ev_ebitda()
        raw_peer_multiples = list(accepted_peer_map.values())
        cleaned_peer_multiples = raw_peer_multiples

        if not cleaned_peer_multiples:
            logger.warning("Peer comparison skipped: no valid peer EV/EBITDA multiples available")
            return ValuationResult(method='Peer Comparison', target_price=0, low_estimate=0, high_estimate=0, confidence=0)

        peer_count = len(cleaned_peer_multiples)

        bear_multiple = float(np.percentile(cleaned_peer_multiples, 25))
        base_multiple = float(np.median(cleaned_peer_multiples))
        bull_multiple = float(np.percentile(cleaned_peer_multiples, 75))

        # 2. Use the same dynamically selected forward/latest EBITDA.
        ebitda, ebitda_period, ebitda_source = self._select_ebitda_for_valuation()
        ebitda = _safe_float(ebitda, 0) or 0

        # 3. Company growth score: prefer 3Y revenue CAGR.
        company_revenue_cagr = _cagr(_series_metric('Revenue'), max_years=3)
        company_ebitda_margin_series = _series_metric('EBITDA Margin')
        if not company_ebitda_margin_series.empty:
            company_ebitda_margin_series = company_ebitda_margin_series.apply(lambda x: x / 100 if x > 1 else x)
            company_margin = float(company_ebitda_margin_series.dropna().iloc[-1])
        else:
            revenue_series = _series_metric('Revenue')
            ebitda_series = _series_metric('EBITDA')
            company_margin = None
            if not revenue_series.empty and not ebitda_series.empty:
                common = revenue_series.index.intersection(ebitda_series.index)
                if len(common) > 0 and revenue_series[common[-1]] > 0:
                    company_margin = float(ebitda_series[common[-1]] / revenue_series[common[-1]])

        # 4. Peer growth and peer margin from peer EBITDA table if available.
        peer_revenue_growth = None
        peer_ebitda_growth = None
        peer_margin = None
        peer_growths = []
        peer_margins = []

        try:
            peer_ebitda_df = self.peer_data.get("peer_ebitda_df")
            if peer_ebitda_df is not None and not peer_ebitda_df.empty:
                peer_ebitda_df = peer_ebitda_df.copy()
                if "year" in peer_ebitda_df.columns:
                    peer_ebitda_df = peer_ebitda_df.set_index("year")
                peer_ebitda_df.index = peer_ebitda_df.index.astype(int)

                for col in peer_ebitda_df.columns:
                    if target_ticker and col == target_ticker:
                        continue
                    values = pd.to_numeric(peer_ebitda_df[col], errors="coerce").dropna().sort_index()
                    if len(values) >= 2:
                        if len(values) > 4:
                            values_for_cagr = values.iloc[-4:]
                        else:
                            values_for_cagr = values
                        start = float(values_for_cagr.iloc[0])
                        end = float(values_for_cagr.iloc[-1])
                        periods = len(values_for_cagr) - 1
                        if start > 0 and end > 0 and periods > 0:
                            g = (end / start) ** (1 / periods) - 1
                            if np.isfinite(g):
                                peer_growths.append(g)

                if peer_growths:
                    peer_ebitda_growth = float(np.median(peer_growths))
        except Exception as e:
            logger.warning(f"Could not calculate peer growth metrics: {e}")

        # Peer revenue CAGR is not available from the current peer package, so use peer EBITDA CAGR as fallback.
        peer_growth = peer_revenue_growth if peer_revenue_growth is not None else peer_ebitda_growth
        company_growth = company_revenue_cagr

        # Peer EBITDA margins are not yet passed directly. Use company margin as neutral fallback.
        peer_margin = float(np.median(peer_margins)) if peer_margins else company_margin

        # 5. Leverage score from Net Debt / EBITDA if available.
        company_net_debt, company_net_debt_source = self._resolve_net_debt()
        company_nd_ebitda = company_net_debt / ebitda if company_net_debt is not None and ebitda > 0 else None
        peer_nd_ebitda = _safe_float(self.financial_data.get("peer_median_net_debt_ebitda"), None)

        # 6. Quality premium factor.
        growth_score = 1.0
        if company_growth is not None and peer_growth is not None and (1 + peer_growth) > 0:
            growth_score = (1 + company_growth) / (1 + peer_growth)
        growth_score = _clamp(growth_score, 0.80, 1.20)

        margin_score = 1.0
        if company_margin is not None and peer_margin is not None and peer_margin > 0:
            margin_score = company_margin / peer_margin
        margin_score = _clamp(margin_score, 0.85, 1.15)

        leverage_score = 1.0
        if peer_nd_ebitda is not None and company_nd_ebitda is not None and company_nd_ebitda > 0:
            leverage_score = peer_nd_ebitda / company_nd_ebitda
        leverage_score = _clamp(leverage_score, 0.90, 1.10)

        # Tier-2 professional model: growth + margin only.
        # Leverage is retained as a reported diagnostic but not used in the default premium factor.
        premium_factor = 0.50 * growth_score + 0.50 * margin_score
        premium_factor = _clamp(premium_factor, 0.85, 1.15)

        target_multiple = base_multiple * premium_factor
        low_multiple = bear_multiple * premium_factor
        high_multiple = bull_multiple * premium_factor

        net_debt = company_net_debt

        if net_debt is None or not self.shares_outstanding or self.shares_outstanding <= 0:
            missing_items = []
            if net_debt is None:
                missing_items.append("net debt")
            if not self.shares_outstanding or self.shares_outstanding <= 0:
                missing_items.append("diluted shares outstanding")
            result = ValuationResult(
                method='Peer Comparison',
                target_price=0,
                low_estimate=0,
                high_estimate=0,
                assumptions={
                    'Error': f"Equity bridge unavailable: {', '.join(missing_items)}",
                    'Net Debt Source': company_net_debt_source,
                },
                confidence=0,
                description="Peer enterprise value calculated, but equity bridge inputs are incomplete",
            )
            self.valuation_results.append(result)
            return result

        if self.shares_outstanding > 0:
            target_price = (ebitda * target_multiple - net_debt) / self.shares_outstanding
            low_price = (ebitda * low_multiple - net_debt) / self.shares_outstanding
            high_price = (ebitda * high_multiple - net_debt) / self.shares_outstanding
        else:
            target_price = low_price = high_price = 0

        # 7. Confidence score based on peer count and dispersion.
        if peer_count >= 8:
            peer_count_score = 1.0
        elif peer_count >= 5:
            peer_count_score = 0.8
        elif peer_count >= 3:
            peer_count_score = 0.5
        else:
            peer_count_score = 0.3

        peer_mean = float(np.mean(cleaned_peer_multiples)) if cleaned_peer_multiples else 0
        peer_std = float(np.std(cleaned_peer_multiples)) if cleaned_peer_multiples else 0
        coefficient_variation = peer_std / peer_mean if peer_mean > 0 else 1.0
        dispersion_score = _clamp(1 - coefficient_variation, 0.3, 1.0)
        confidence = 0.6 * peer_count_score + 0.4 * dispersion_score
        confidence = _clamp(confidence, 0.3, 0.8)

        warnings = []
        if peer_count < 5:
            warnings.append("Limited peer set: fewer than 5 clean peers; treat as directional")
        if coefficient_variation > 0.50:
            warnings.append("High peer multiple dispersion")
        if premium_factor >= 1.15 or premium_factor <= 0.85:
            warnings.append("Premium factor reached model cap")
        if target_multiple > 2.0 * base_multiple:
            warnings.append("Target multiple more than 2x peer median")
        if target_multiple < 0.5 * base_multiple:
            warnings.append("Target multiple less than 0.5x peer median")

        print("DEBUG PEER COMPARISON")
        print("Raw peer multiples:", raw_peer_multiples)
        print("Cleaned peer multiples:", cleaned_peer_multiples)
        print("Accepted peers:", accepted_peer_map)
        print("Rejected peers:", rejected_peer_map)
        print("Bear/Base/Bull multiples:", bear_multiple, base_multiple, bull_multiple)
        print("Growth Score:", growth_score)
        print("Margin Score:", margin_score)
        print("Leverage Score:", leverage_score)
        print("Premium Factor:", premium_factor)
        print("Target Multiple:", target_multiple)
        print("Confidence:", confidence)
        print("Warnings:", warnings)

        result = ValuationResult(
            method='Peer Comparison',
            target_price=max(target_price, 0),
            low_estimate=max(low_price, 0),
            high_estimate=max(high_price, 0),
            assumptions={
                'Peer Base Multiple': base_multiple,
                'EBITDA Period': ebitda_period or 'N/A',
                'EBITDA Source': ebitda_source,
                'Peer Bear Multiple': bear_multiple,
                'Peer Bull Multiple': bull_multiple,
                'Adjusted Target Multiple': target_multiple,
                'Premium Factor': f"{premium_factor:.2f}x",
                'Growth Score': f"{growth_score:.2f}x",
                'Margin Score': f"{margin_score:.2f}x",
                'Leverage Score Diagnostic': f"{leverage_score:.2f}x",
                'Company Revenue CAGR': f"{company_growth:.1%}" if company_growth is not None else "N/A",
                'Peer Growth': f"{peer_growth:.1%}" if peer_growth is not None else "N/A",
                'Company EBITDA Margin': f"{company_margin:.1%}" if company_margin is not None else "N/A",
                'Company Net Debt/EBITDA': f"{company_nd_ebitda:.2f}x" if company_nd_ebitda is not None else "N/A",
                'Net Debt Used': net_debt,
                'Net Debt Source': company_net_debt_source,
                'Diluted Shares Outstanding': self.shares_outstanding,
                'Peer Count': peer_count,
                'Accepted Peer Multiples': accepted_peer_map,
                'Rejected Peers': rejected_peer_map,
                'Peer Dispersion': f"{coefficient_variation:.1%}",
                'Warnings': "; ".join(warnings) if warnings else "None"
            },
            confidence=confidence,
            description=f"Based on {peer_count} cleaned peer companies with quality-adjusted median EV/EBITDA multiple"
        )

        self.valuation_results.append(result)
        logger.info(f"✅ Peer comparison valuation: ₹{target_price:.2f}")
        return result

    def calculate_dcf_valuation(self, assumptions: Dict = None) -> ValuationResult:
        """
        Driver-based FCFF DCF valuation.

        Professional logic:
        - Revenue growth is linked to historical growth and nominal GDP, then fades toward mature growth.
        - EBITDA margin fades from latest margin toward normalized historical margin.
        - D&A, Capex, NWC, Tax, and WACC are derived from company data when available.
        - If company data is unavailable, the model uses transparent fallback assumptions rather than silent hardcoding.
        - FCFF = EBIT(1-tax) + D&A - Capex - Change in NWC.
        """
        logger.info("Calculating driver-based DCF valuation...")

        decision = self.assess_valuation_applicability()["methods"]["DCF"]
        if not decision["eligible"]:
            return self.add_method_exclusion("DCF", decision)

        assumptions = assumptions or {}

        def _safe_float(value, default=None):
            try:
                if value is None or pd.isna(value):
                    return default
                if isinstance(value, str):
                    value = value.replace("₹", "").replace(",", "").replace("%", "").strip()
                return float(value)
            except Exception:
                return default

        def _clamp(value, low, high):
            if value is None or pd.isna(value):
                return None
            return max(low, min(high, float(value)))

        def _median_clean(values, low=None, high=None, default=None):
            clean = []
            for v in values:
                v = _safe_float(v)
                if v is None or not np.isfinite(v):
                    continue
                if low is not None and v < low:
                    continue
                if high is not None and v > high:
                    continue
                clean.append(v)
            if clean:
                return float(np.median(clean))
            return default

        analysis_df = self.financial_data.get("analysis")
        if analysis_df is None or analysis_df.empty:
            logger.warning("No analysis dataframe available for DCF")
            return ValuationResult(method="DCF", target_price=0, low_estimate=0, high_estimate=0, confidence=0)

        actual_years = sorted(
            [c for c in analysis_df.columns if isinstance(c, str) and c.endswith("A")],
            key=lambda x: int(x.replace("A", ""))
        )
        if not actual_years:
            logger.warning("No actual years available for DCF")
            return ValuationResult(method="DCF", target_price=0, low_estimate=0, high_estimate=0, confidence=0)

        def _metric_series(metric_name: str) -> pd.Series:
            row = analysis_df[analysis_df["metrics"] == metric_name]
            if row.empty:
                return pd.Series(dtype="float64")
            values = {}
            for year in actual_years:
                val = _safe_float(row[year].iloc[0])
                if val is not None:
                    values[year] = val
            return pd.Series(values, dtype="float64")

        revenue_series = _metric_series("Revenue")
        ebitda_series = _metric_series("EBITDA")
        ebitda_margin_series = _metric_series("EBITDA Margin")

        if revenue_series.empty or ebitda_series.empty:
            logger.warning("Revenue or EBITDA missing for DCF")
            return ValuationResult(method="DCF", target_price=0, low_estimate=0, high_estimate=0, confidence=0)

        if not ebitda_margin_series.empty:
            ebitda_margin_series = ebitda_margin_series.apply(lambda x: x / 100 if x > 1 else x)
        else:
            ebitda_margin_series = ebitda_series / revenue_series.reindex(ebitda_series.index)

        latest_revenue = float(revenue_series.dropna().iloc[-1])
        latest_ebitda_margin = float(ebitda_margin_series.dropna().iloc[-1])
        normalized_ebitda_margin = float(ebitda_margin_series.dropna().median())

        # --- GDP-linked revenue growth ---
        nominal_gdp_growth = _safe_float(
            assumptions.get("nominal_gdp_growth", self.financial_data.get("nominal_gdp_growth")),
            None
        )
        if nominal_gdp_growth is None:
            # Broad India nominal GDP fallback: real GDP + inflation. This is a model fallback, not company-specific hardcoding.
            nominal_gdp_growth = _safe_float(assumptions.get("fallback_nominal_gdp_growth"), 0.10)
            gdp_source = "Fallback nominal GDP"
        else:
            gdp_source = "Provided nominal GDP"

        requested_terminal_growth = _safe_float(
            assumptions.get("terminal_growth", self.financial_data.get("terminal_growth")),
            None
        )
        if requested_terminal_growth is None:
            requested_terminal_growth = min(nominal_gdp_growth * 0.55, 0.055)
            terminal_source = "GDP-linked fallback"
        else:
            terminal_source = "Provided terminal growth"

        revenue_forecast = build_dynamic_revenue_forecast(
            revenue_series.to_dict(),
            nominal_gdp_growth=nominal_gdp_growth,
            terminal_growth=requested_terminal_growth,
            forecast_years=3,
        )
        historical_revenue_growth = revenue_forecast["historical_median_growth"]
        latest_revenue_growth = revenue_forecast["latest_growth"]
        company_growth_multiplier = revenue_forecast["company_growth_multiplier"]
        growth_stage = revenue_forecast["growth_stage"]
        starting_growth = revenue_forecast["starting_growth"]
        mature_growth = revenue_forecast["mature_growth"]
        terminal_growth = revenue_forecast["terminal_growth"]
        if abs(terminal_growth - requested_terminal_growth) > 1e-12:
            terminal_source += "; reduced for company growth stage"

        # --- EBITDA margin: shared mean-reversion logic ---
        margin_diagnostics = build_dynamic_margin_forecast(
            ebitda_margin_series.to_dict(),
            growth_stage=growth_stage,
            forecast_periods=0,
            convergence_years=10,
            bounds=(0.03, 0.45),
        )
        margin_persistence = margin_diagnostics["persistence"]
        normalized_ebitda_margin = margin_diagnostics["historical_median"]
        target_ebitda_margin = margin_diagnostics["target_margin"]

        # --- Dynamic operating ratios ---
        income_df = self.financial_data.get("income_statement", pd.DataFrame())
        cashflow_df = self.financial_data.get("cash_flow", pd.DataFrame())
        balance_df = self.financial_data.get("balance_sheet", pd.DataFrame())

        def _row_values(df: pd.DataFrame, column_options: List[str]) -> List[float]:
            if df is None or df.empty:
                return []
            for col in column_options:
                if col in df.columns:
                    return pd.to_numeric(df[col], errors="coerce").dropna().tolist()
            return []

        def _ratio_from_df(numerator_df, numerator_cols, denominator_df, denominator_cols, low, high):
            nums = _row_values(numerator_df, numerator_cols)
            dens = _row_values(denominator_df, denominator_cols)
            ratios = []
            for n, d in zip(nums, dens):
                if d and d != 0:
                    ratios.append(abs(float(n)) / abs(float(d)))
            return _median_clean(ratios, low=low, high=high, default=None)

        def _operating_nwc_history() -> List[float]:
            """Operating NWC excludes cash/investments and current debt."""
            current_assets = _row_values(
                balance_df, ["Current Assets", "Total Current Assets", "totalCurrentAssets"]
            )
            current_liabilities = _row_values(
                balance_df, ["Current Liabilities", "Total Current Liabilities", "totalCurrentLiabilities"]
            )
            cash_and_investments = _row_values(
                balance_df,
                [
                    "Cash Cash Equivalents And Short Term Investments",
                    "Cash And Cash Equivalents",
                    "Cash Financial",
                    "cashAndShortTermInvestments",
                ],
            )
            current_debt = _row_values(
                balance_df,
                [
                    "Current Debt And Capital Lease Obligation",
                    "Current Debt",
                    "shortTermDebt",
                ],
            )
            if not all([current_assets, current_liabilities, cash_and_investments, current_debt]):
                return []
            return [
                (float(ca) - float(cash)) - (float(cl) - float(debt))
                for ca, cl, cash, debt in zip(
                    current_assets, current_liabilities, cash_and_investments, current_debt
                )
            ]

        # D&A as % of revenue.
        da_pct_revenue = _safe_float(assumptions.get("da_pct_revenue", self.financial_data.get("da_pct_revenue")), None)
        da_source = "Provided"
        if da_pct_revenue is None:
            da_pct_revenue = _ratio_from_df(
                income_df,
                ["Reconciled Depreciation", "Depreciation And Amortization", "depreciationAndAmortization"],
                income_df,
                ["Total Revenue", "Operating Revenue", "Revenue", "revenue"],
                low=0.005,
                high=0.12
            )
            da_source = "Historical D&A / Revenue" if da_pct_revenue is not None else "Fallback"
        if da_pct_revenue is None:
            da_pct_revenue = 0.03

        # Tax rate from historical effective tax rate, with statutory-style fallback.
        tax_rate = _safe_float(assumptions.get("tax_rate", self.financial_data.get("tax_rate")), None)
        tax_source = "Provided"
        if tax_rate is None:
            tax_rates = []
            if income_df is not None and not income_df.empty:
                tax_vals = _row_values(income_df, ["Tax Provision", "taxProvision"])
                pretax_vals = _row_values(income_df, ["Pretax Income", "incomeBeforeTax"])
                for tax, pretax in zip(tax_vals, pretax_vals):
                    if pretax and pretax > 0:
                        tax_rates.append(float(tax) / float(pretax))
            tax_rate = _median_clean(tax_rates, low=0.05, high=0.40, default=None)
            tax_source = "Historical effective tax rate" if tax_rate is not None else "Fallback"
        if tax_rate is None:
            tax_rate = 0.25
        tax_rate = _clamp(tax_rate, 0.0, 0.40)

        # Working capital as % of revenue. This restores ERA's original DCF
        # convention: total current assets less total current liabilities.
        nwc_pct_revenue = _safe_float(assumptions.get("nwc_pct_revenue", self.financial_data.get("nwc_pct_revenue")), None)
        nwc_source = "Provided"
        if nwc_pct_revenue is None:
            nwc_ratios = []
            if balance_df is not None and not balance_df.empty:
                current_assets = _row_values(
                    balance_df,
                    ["Current Assets", "Total Current Assets", "totalCurrentAssets"],
                )
                current_liabilities = _row_values(
                    balance_df,
                    ["Current Liabilities", "Total Current Liabilities", "totalCurrentLiabilities"],
                )
                revenues = _row_values(income_df, ["Total Revenue", "Operating Revenue", "Revenue", "revenue"])
                for ca, cl, rev in zip(current_assets, current_liabilities, revenues):
                    if rev and rev != 0:
                        nwc_ratios.append((float(ca) - float(cl)) / float(rev))
            nwc_pct_revenue = _median_clean(nwc_ratios, low=-0.20, high=0.40, default=None)
            nwc_source = "Historical NWC / Revenue" if nwc_pct_revenue is not None else "Fallback"
        if nwc_pct_revenue is None:
            nwc_pct_revenue = 0.02

        # Sales-to-capital ratio using the same invested-capital proxy as the
        # original ERA DCF: net PPE plus total working capital.
        sales_to_capital = _safe_float(assumptions.get("sales_to_capital", self.financial_data.get("sales_to_capital")), None)
        stc_source = "Provided"
        if sales_to_capital is None:
            stc_values = []
            if balance_df is not None and not balance_df.empty and income_df is not None and not income_df.empty:
                revenues = _row_values(income_df, ["Total Revenue", "Operating Revenue", "Revenue", "revenue"])
                ppe = _row_values(balance_df, ["Net PPE", "Net Property Plant And Equipment", "Property Plant Equipment", "netPPE"])
                current_assets = _row_values(balance_df, ["Current Assets", "Total Current Assets", "totalCurrentAssets"])
                current_liabilities = _row_values(balance_df, ["Current Liabilities", "Total Current Liabilities", "totalCurrentLiabilities"])
                for rev, p, ca, cl in zip(revenues, ppe, current_assets, current_liabilities):
                    invested_capital_proxy = float(p) + (float(ca) - float(cl))
                    if invested_capital_proxy > 0:
                        stc_values.append(float(rev) / invested_capital_proxy)
            sales_to_capital = _median_clean(stc_values, low=0.3, high=8.0, default=None)
            stc_source = "Historical Sales-to-Capital" if sales_to_capital is not None else "Fallback"
        if sales_to_capital is None:
            sales_to_capital = 2.0

        # Capex fallback only used if sales-to-capital reinvestment cannot be applied.
        capex_pct_revenue = _safe_float(assumptions.get("capex_pct_revenue", self.financial_data.get("capex_pct_revenue")), None)
        capex_source = "Provided"
        if capex_pct_revenue is None:
            capex_pct_revenue = _ratio_from_df(
                cashflow_df,
                ["Capital Expenditure", "capitalExpenditure", "Capital Expenditures"],
                income_df,
                ["Total Revenue", "Operating Revenue", "Revenue", "revenue"],
                low=0.005,
                high=0.30
            )
            capex_source = "Historical Capex / Revenue" if capex_pct_revenue is not None else "Sales-to-capital reinvestment fallback"

        # Preserve the original ERA showcase DCF when explicitly requested.
        # Revenue, margin, terminal growth, beta, ERP, cost of debt and WACC
        # remain dynamic; only the four operating conversion assumptions use
        # the original transparent benchmark values.
        if assumptions.get("use_original_era_dcf"):
            da_pct_revenue = 0.03
            da_source = "Original ERA benchmark assumption"
            tax_rate = 0.25
            tax_source = "Original ERA benchmark assumption"
            nwc_pct_revenue = 0.02
            nwc_source = "Original ERA benchmark assumption"
            sales_to_capital = 2.0
            stc_source = "Original ERA benchmark assumption"
            capex_pct_revenue = None
            capex_source = "Original ERA sales-to-capital reinvestment method"

        # --- Dynamic WACC: CAPM equity cost + company debt cost + market-value weights ---
        wacc = _safe_float(assumptions.get("wacc", self.financial_data.get("wacc")), None)
        wacc_source = "Provided WACC"
        risk_free_rate = None
        risk_free_source = "N/A"
        equity_risk_premium = None
        erp_source = "N/A"
        erp_diagnostics = {}
        beta = None
        beta_source = "N/A"
        beta_observations = 0
        cost_of_equity = None
        cost_of_debt = None
        cost_of_debt_source = "N/A"
        market_cap = None
        total_debt = None
        equity_weight = None
        debt_weight = None
        if wacc is None:
            risk_free_rate = _safe_float(assumptions.get("risk_free_rate", self.financial_data.get("risk_free_rate")), None)
            equity_risk_premium = _safe_float(assumptions.get("equity_risk_premium", self.financial_data.get("equity_risk_premium")), None)
            beta = _safe_float(assumptions.get("beta", self.financial_data.get("beta")), None)
            cost_of_debt = _safe_float(assumptions.get("cost_of_debt", self.financial_data.get("cost_of_debt")), None)
            total_debt = _safe_float(self.financial_data.get("total_debt"), None)
            market_cap = _safe_float(self.financial_data.get("market_cap"), None)

            if risk_free_rate is None:
                risk_free_rate = _safe_float(assumptions.get("fallback_risk_free_rate"), 0.070)
                risk_free_source = "India 10Y government yield fallback"
            else:
                risk_free_source = "Provided India 10Y government yield"

            if equity_risk_premium is not None:
                erp_source = "Provided India equity risk premium"
            else:
                erp_market_ticker = str(
                    assumptions.get("erp_market_ticker")
                    or self.financial_data.get("erp_market_ticker")
                    or "^NSEI"
                )
                calculated_erp, erp_diagnostics = self._calculate_historical_market_erp(
                    risk_free_rate,
                    market_ticker=erp_market_ticker,
                )
                if calculated_erp is not None:
                    equity_risk_premium = calculated_erp
                    erp_source = "12-year annualized arithmetic monthly NIFTY excess return"
                else:
                    equity_risk_premium = _safe_float(
                        assumptions.get("fallback_equity_risk_premium"),
                        0.0433,
                    )
                    erp_source = "Sourced mature-market ERP fallback (4.33%)"

            company_ticker = str(self.financial_data.get("company_ticker") or "")
            benchmark_ticker = str(
                assumptions.get("benchmark_ticker")
                or self.financial_data.get("benchmark_ticker")
                or "^NSEI"
            )
            calculated_beta = None
            if company_ticker:
                calculated_beta, beta_observations, calculated_beta_source = self._calculate_market_beta(
                    company_ticker,
                    benchmark=benchmark_ticker,
                )
            else:
                calculated_beta_source = "Company ticker unavailable"

            if calculated_beta is not None:
                beta = calculated_beta
                beta_source = calculated_beta_source
            elif beta is not None:
                beta = _clamp(beta, 0.25, 2.50)
                beta_source = f"Yahoo/company beta fallback; {calculated_beta_source}"
            else:
                beta = 1.0
                beta_source = f"Market beta fallback (1.00); {calculated_beta_source}"

            if market_cap is None and self.current_price and self.shares_outstanding:
                market_cap = self.current_price * self.shares_outstanding

            wacc_income_df = self.financial_data.get("wacc_income_statement", income_df)
            wacc_balance_df = self.financial_data.get("wacc_balance_sheet", balance_df)

            if cost_of_debt is None:
                debt_cost_observations = []
                if wacc_income_df is not None and not wacc_income_df.empty:
                    interest_column = next(
                        (c for c in ["Interest Expense", "Interest Expense Non Operating", "interestExpense"] if c in wacc_income_df.columns),
                        None,
                    )
                    debt_column = next(
                        (c for c in ["Total Debt", "totalDebt"] if wacc_balance_df is not None and c in wacc_balance_df.columns),
                        None,
                    )
                    if interest_column and debt_column:
                        income_work = wacc_income_df.copy()
                        balance_work = wacc_balance_df.copy()
                        if "year" in income_work.columns and "year" in balance_work.columns:
                            interest_by_year = income_work.set_index("year")[interest_column]
                            debt_by_year = balance_work.set_index("year")[debt_column].sort_index()
                            for year in sorted(set(interest_by_year.index).intersection(debt_by_year.index), reverse=True)[:3]:
                                interest = _safe_float(interest_by_year.loc[year], None)
                                current_debt = _safe_float(debt_by_year.loc[year], None)
                                previous_debt = _safe_float(debt_by_year.get(year - 1), current_debt)
                                if interest is not None and current_debt and current_debt > 0:
                                    average_debt = (current_debt + (previous_debt or current_debt)) / 2
                                    if average_debt > 0:
                                        debt_cost_observations.append(abs(interest) / average_debt)
                        else:
                            interest_vals = pd.to_numeric(income_work[interest_column], errors="coerce").dropna().tolist()
                            debt_vals = pd.to_numeric(balance_work[debt_column], errors="coerce").dropna().tolist()
                            for interest, debt in zip(interest_vals, debt_vals):
                                if debt and debt > 0:
                                    debt_cost_observations.append(abs(float(interest)) / abs(float(debt)))

                cost_of_debt = _median_clean(debt_cost_observations, low=0.01, high=0.20, default=None)
                if cost_of_debt is not None:
                    cost_of_debt_source = f"Median interest expense / average gross debt ({len(debt_cost_observations)} years)"

            if cost_of_debt is None:
                cost_of_debt = _safe_float(assumptions.get("fallback_cost_of_debt"), 0.075)
                cost_of_debt_source = "Pre-tax cost of debt fallback"
            elif cost_of_debt_source == "N/A":
                cost_of_debt_source = "Provided pre-tax cost of debt"

            if total_debt is None and wacc_balance_df is not None and not wacc_balance_df.empty:
                debt_values = _row_values(wacc_balance_df, ["Total Debt", "totalDebt"])
                if debt_values:
                    total_debt = _safe_float(debt_values[0], None)

            cost_of_equity = risk_free_rate + beta * equity_risk_premium

            if cost_of_equity is not None and cost_of_debt is not None and total_debt is not None and market_cap is not None and (market_cap + total_debt) > 0:
                equity_weight = market_cap / (market_cap + total_debt)
                debt_weight = total_debt / (market_cap + total_debt)
                wacc = equity_weight * cost_of_equity + debt_weight * cost_of_debt * (1 - tax_rate)
                wacc_source = "CAPM + company debt cost + current market-value capital structure"
            elif cost_of_equity is not None:
                wacc = cost_of_equity
                equity_weight = 1.0
                debt_weight = 0.0
                wacc_source = "Cost of equity fallback (capital structure unavailable)"
            else:
                # Transparent broad fallback when market inputs are not available.
                wacc = _safe_float(assumptions.get("fallback_wacc"), 0.105)
                wacc_source = "Fallback WACC"

        wacc = _clamp(wacc, 0.06, 0.18)
        if wacc <= terminal_growth:
            terminal_growth = max(0.0, wacc - 0.02)

        projection_years = int(_safe_float(assumptions.get("projection_years"), 10))
        dcf_margin_forecast = build_dynamic_margin_forecast(
            ebitda_margin_series.to_dict(),
            growth_stage=growth_stage,
            forecast_periods=projection_years,
            convergence_years=projection_years,
            bounds=(0.03, 0.45),
        )
        dcf_margin_path = dcf_margin_forecast["margin_path"]

        def _run_dcf_case(case_wacc: float, case_terminal_growth: float) -> Tuple[float, List[Dict]]:
            revenue = latest_revenue
            previous_nwc = latest_revenue * nwc_pct_revenue
            pv_fcff = 0.0
            forecast_rows = []

            for year in range(1, projection_years + 1):
                fade = (year - 1) / max(projection_years - 1, 1)
                revenue_growth = starting_growth + fade * (mature_growth - starting_growth)
                revenue *= (1 + revenue_growth)
                revenue_increase = revenue - (forecast_rows[-1]["revenue"] if forecast_rows else latest_revenue)

                ebitda_margin = dcf_margin_path[year - 1]

                ebitda = revenue * ebitda_margin
                depreciation = revenue * da_pct_revenue
                ebit = ebitda - depreciation
                nopat = ebit * (1 - tax_rate)

                # Restore the original ERA classic FCFF construction:
                # NOPAT + D&A - capex - change in working capital.
                maintenance_capex = depreciation
                growth_capex = (
                    max(revenue_increase, 0) / sales_to_capital
                    if sales_to_capital and sales_to_capital > 0 else 0
                )
                sales_to_capital_capex = maintenance_capex + growth_capex
                ratio_capex = revenue * capex_pct_revenue if capex_pct_revenue is not None else None
                capex = max(maintenance_capex, sales_to_capital_capex)
                if ratio_capex is not None:
                    capex = max(capex, ratio_capex * 0.75)

                current_nwc = revenue * nwc_pct_revenue
                change_nwc = current_nwc - previous_nwc
                total_reinvestment = capex - depreciation + change_nwc
                fcff = nopat + depreciation - capex - change_nwc
                reinvestment_rate = (
                    total_reinvestment / nopat if nopat > 0 else 0
                )

                pv_fcff += fcff / ((1 + case_wacc) ** year)
                previous_nwc = current_nwc

                forecast_rows.append({
                    "year": year,
                    "revenue_growth": revenue_growth,
                    "revenue": revenue,
                    "ebitda_margin": ebitda_margin,
                    "ebitda": ebitda,
                    "depreciation": depreciation,
                    "capex": capex,
                    "change_nwc": change_nwc,
                    "total_reinvestment": total_reinvestment,
                    "reinvestment_rate": reinvestment_rate,
                    "fcff": fcff,
                })

            final_fcff = forecast_rows[-1]["fcff"]
            if case_wacc <= case_terminal_growth:
                case_terminal_growth = max(0.0, case_wacc - 0.02)
            terminal_value = final_fcff * (1 + case_terminal_growth) / (case_wacc - case_terminal_growth)
            pv_terminal = terminal_value / ((1 + case_wacc) ** projection_years)
            enterprise_value = pv_fcff + pv_terminal
            return enterprise_value, forecast_rows

        enterprise_value, forecast_rows = _run_dcf_case(wacc, terminal_growth)
        low_ev, _ = _run_dcf_case(wacc + 0.01, max(0.0, terminal_growth - 0.005))
        high_ev, _ = _run_dcf_case(max(0.01, wacc - 0.01), terminal_growth + 0.005)

        # Restore the original DCF bridge: prefer the reported Net Debt field.
        # If it is absent, retain the newer auditable component fallback.
        net_debt = _safe_float(self.financial_data.get("net_debt"), None)
        if net_debt is not None:
            net_debt_source = "Reported net debt"
        else:
            net_debt, net_debt_source = self._resolve_net_debt()
        if net_debt is None:
            result = ValuationResult(
                method="DCF",
                target_price=0,
                low_estimate=0,
                high_estimate=0,
                assumptions={
                    "Error": "DCF equity bridge unavailable: net debt could not be reported or derived",
                    "Enterprise Value": enterprise_value,
                    "Net Debt Source": net_debt_source,
                },
                confidence=0,
                description="DCF enterprise value calculated, but equity bridge inputs are incomplete",
                eligible_for_synthesis=False,
                method_fit_score=0.0,
                exclusion_reason="DCF equity bridge unavailable: net debt could not be reported or derived",
                weight_reason="Zero weight because the enterprise-to-equity bridge is incomplete.",
            )
            self.valuation_results.append(result)
            return result
        equity_value = enterprise_value - net_debt
        low_equity_value = low_ev - net_debt
        high_equity_value = high_ev - net_debt

        if self.shares_outstanding > 0:
            target_price = equity_value / self.shares_outstanding
            low_price = low_equity_value / self.shares_outstanding
            high_price = high_equity_value / self.shares_outstanding
        else:
            target_price = low_price = high_price = 0

        print("DEBUG DRIVER-BASED DCF")
        print("Growth Stage:", growth_stage)
        print("GDP Source:", gdp_source)
        print("Historical Revenue Growth:", historical_revenue_growth)
        print("Starting Revenue Growth:", starting_growth)
        print("Mature Revenue Growth:", mature_growth)
        print("Latest EBITDA Margin:", latest_ebitda_margin)
        print("Target EBITDA Margin:", target_ebitda_margin)
        print("D&A % Revenue:", da_pct_revenue, da_source)
        print("Tax Rate:", tax_rate, tax_source)
        print("NWC % Revenue:", nwc_pct_revenue, nwc_source)
        print("Sales-to-Capital:", sales_to_capital, stc_source)
        print("Capex % Revenue:", capex_pct_revenue, capex_source)
        print("WACC:", wacc, wacc_source)
        print("Risk-free Rate:", risk_free_rate, risk_free_source)
        print("Beta:", beta, beta_source, "Observations:", beta_observations)
        print("Equity Risk Premium:", equity_risk_premium, erp_source)
        if erp_diagnostics:
            print("ERP Diagnostics:", erp_diagnostics)
        print("Cost of Equity:", cost_of_equity)
        print("Pre-tax Cost of Debt:", cost_of_debt, cost_of_debt_source)
        print("Capital Weights:", equity_weight, debt_weight)
        print("Terminal Growth:", terminal_growth, terminal_source)
        print("Enterprise Value:", enterprise_value)
        print("Net Debt Used:", net_debt)
        print("Shares Outstanding:", self.shares_outstanding)

        explicit_forecast_value = sum(
            row["fcff"] / ((1 + wacc) ** row["year"])
            for row in forecast_rows
        )
        present_value_terminal = enterprise_value - explicit_forecast_value
        terminal_value_share = (
            present_value_terminal / enterprise_value if enterprise_value > 0 else 1.0
        )
        wacc_terminal_spread = wacc - terminal_growth
        normalized_ebit_margin = max(target_ebitda_margin - da_pct_revenue, 0.0)
        implied_return_on_new_capital = (
            normalized_ebit_margin * (1 - tax_rate) * sales_to_capital
        )
        first_year_reinvestment_rate = forecast_rows[0]["reinvestment_rate"]

        if sales_to_capital >= 2.0 and first_year_reinvestment_rate <= 0.65:
            reinvestment_quality = 1.00
        elif sales_to_capital >= 1.5 and first_year_reinvestment_rate <= 0.80:
            reinvestment_quality = 0.85
        elif sales_to_capital >= 1.0 and first_year_reinvestment_rate <= 1.00:
            reinvestment_quality = 0.65
        else:
            reinvestment_quality = 0.45
        if implied_return_on_new_capital <= wacc + 0.01:
            reinvestment_quality = min(reinvestment_quality, 0.55)

        def _driver_source_quality(source: str) -> float:
            source_lower = str(source or "").lower()
            if "provided" in source_lower or "historical" in source_lower:
                return 1.0
            if "sales-to-capital reinvestment" in source_lower:
                return 0.85 if "historical" in str(stc_source).lower() else 0.45
            if "fallback" in source_lower:
                return 0.45
            return 0.60

        operating_driver_quality = float(np.mean([
            _driver_source_quality(da_source),
            _driver_source_quality(tax_source),
            _driver_source_quality(nwc_source),
            _driver_source_quality(stc_source),
            _driver_source_quality(capex_source),
        ]))
        if wacc_source == "Provided WACC":
            wacc_quality = 0.85
        elif "CAPM + company debt cost" in wacc_source:
            risk_free_quality = (
                1.00 if "provided" in str(risk_free_source).lower() else 0.65
            )
            if "provided" in str(erp_source).lower():
                erp_quality = 0.95
            elif "12-year annualized" in str(erp_source):
                erp_quality = 0.90
            else:
                erp_quality = 0.55
            if beta_observations >= 104 and "Calculated" in str(beta_source):
                beta_quality = 1.00
            elif "Yahoo/company beta fallback" in str(beta_source):
                beta_quality = 0.65
            else:
                beta_quality = 0.45
            if "Median interest expense" in str(cost_of_debt_source):
                debt_cost_quality = 0.95
            elif "Provided" in str(cost_of_debt_source):
                debt_cost_quality = 0.85
            else:
                debt_cost_quality = 0.50
            capital_structure_quality = (
                0.95 if equity_weight is not None and debt_weight is not None else 0.55
            )
            wacc_quality = (
                0.15 * risk_free_quality
                + 0.20 * erp_quality
                + 0.25 * beta_quality
                + 0.20 * debt_cost_quality
                + 0.20 * capital_structure_quality
            )
        elif "Cost of equity fallback" in wacc_source:
            wacc_quality = 0.60
        else:
            wacc_quality = 0.45

        actual_history_quality = min(len(actual_years) / 5.0, 1.0)
        gdp_quality = 1.0 if gdp_source == "Provided nominal GDP" else 0.70
        margin_history_quality = min(len(ebitda_margin_series.dropna()) / 5.0, 1.0)
        revenue_forecast_quality = float(np.mean([
            actual_history_quality,
            margin_history_quality,
            gdp_quality,
        ]))
        if terminal_value_share <= 0.65:
            terminal_share_quality = 1.00
        elif terminal_value_share <= 0.75:
            terminal_share_quality = 0.85
        elif terminal_value_share <= 0.85:
            terminal_share_quality = 0.65
        else:
            terminal_share_quality = 0.45
        if wacc_terminal_spread >= 0.04:
            spread_quality = 1.00
        elif wacc_terminal_spread >= 0.03:
            spread_quality = 0.85
        elif wacc_terminal_spread >= 0.02:
            spread_quality = 0.65
        else:
            spread_quality = 0.40
        terminal_value_quality = (terminal_share_quality + spread_quality) / 2

        weight_factors = {
            "operating_driver_quality": operating_driver_quality,
            "reinvestment_economics_quality": reinvestment_quality,
            "wacc_quality": wacc_quality,
            "historical_depth": actual_history_quality,
            "forecast_evidence": revenue_forecast_quality,
            "terminal_value_quality": terminal_value_quality,
            "enterprise_to_equity_bridge": 1.0,
        }
        factor_weights = {
            "operating_driver_quality": 0.20,
            "reinvestment_economics_quality": 0.15,
            "wacc_quality": 0.20,
            "historical_depth": 0.15,
            "forecast_evidence": 0.15,
            "terminal_value_quality": 0.075,
            "enterprise_to_equity_bridge": 0.075,
        }
        dcf_confidence = sum(
            weight_factors[key] * factor_weights[key] for key in factor_weights
        )
        validation_warnings = []
        fallback_sources = [
            name for name, source in {
                "D&A": da_source,
                "tax": tax_source,
                "NWC": nwc_source,
                "sales-to-capital": stc_source,
                "capex": capex_source,
            }.items()
            if "fallback" in str(source).lower()
        ]
        if fallback_sources:
            validation_warnings.append(
                "Fallback operating drivers used: " + ", ".join(fallback_sources)
            )
        if terminal_value_share > 0.80:
            validation_warnings.append(
                f"Terminal value is {terminal_value_share:.1%} of enterprise value"
            )
        if wacc_terminal_spread < 0.025:
            validation_warnings.append(
                f"WACC-terminal growth spread is narrow at {wacc_terminal_spread:.1%}"
            )
        if first_year_reinvestment_rate > 0.80:
            validation_warnings.append(
                f"First-year reinvestment is high at {first_year_reinvestment_rate:.1%} of NOPAT"
            )
        if implied_return_on_new_capital <= wacc + 0.01:
            validation_warnings.append(
                f"Implied return on new capital ({implied_return_on_new_capital:.1%}) is close to WACC ({wacc:.1%}); DCF is highly reinvestment-sensitive"
            )
        if not (low_price <= target_price <= high_price):
            validation_warnings.append("Target-price range ordering failed")
        if equity_value <= 0:
            validation_warnings.append("Enterprise value does not cover net debt")
        fatal_warnings = {
            "Target-price range ordering failed",
            "Enterprise value does not cover net debt",
        }
        validation_failed = any(
            warning in fatal_warnings for warning in validation_warnings
        )
        if validation_failed:
            dcf_confidence = 0.0
        dcf_method_fit = decision.get("fit_score", 0.0)
        if reinvestment_quality <= 0.55:
            dcf_method_fit = min(dcf_method_fit, 0.75)
        elif reinvestment_quality <= 0.65:
            dcf_method_fit = min(dcf_method_fit, 0.82)
        weight_reason = (
            f"Evidence quality {dcf_confidence:.0%}: operating drivers {operating_driver_quality:.0%}, "
            f"reinvestment economics {reinvestment_quality:.0%}, WACC evidence {wacc_quality:.0%}, "
            f"{len(actual_years)} actual years, "
            f"terminal value {terminal_value_share:.0%} of EV, and a complete net-debt/share bridge."
        )

        result = ValuationResult(
            method="DCF",
            target_price=max(target_price, 0),
            low_estimate=max(low_price, 0),
            high_estimate=max(high_price, 0),
            assumptions={
                "Growth Stage": growth_stage,
                "Nominal GDP Growth": nominal_gdp_growth,
                "GDP Source": gdp_source,
                "Company Growth Multiplier": company_growth_multiplier,
                "Latest Historical Revenue Growth": latest_revenue_growth,
                "Historical Median Revenue Growth": historical_revenue_growth,
                "Historical Revenue CAGR": revenue_forecast["historical_cagr"],
                "GDP-linked Revenue Growth": revenue_forecast["gdp_linked_growth"],
                "Revenue Growth Observations Excluded": revenue_forecast["excluded_growth_observations"],
                "Revenue Forecast Source": revenue_forecast["source"],
                "Starting Revenue Growth": starting_growth,
                "Mature Revenue Growth": mature_growth,
                "Terminal Growth": terminal_growth,
                "Terminal Growth Source": terminal_source,
                "WACC": wacc,
                "WACC Source": wacc_source,
                "Risk-free Rate": risk_free_rate if risk_free_rate is not None else "Included in provided WACC",
                "Risk-free Rate Source": risk_free_source,
                "Beta": beta if beta is not None else "Included in provided WACC",
                "Beta Source": beta_source,
                "Beta Benchmark": self.financial_data.get("benchmark_ticker", "^NSEI"),
                "Beta Lookback": "3 years, weekly adjusted returns",
                "Beta Observations": beta_observations,
                "India Equity Risk Premium": equity_risk_premium if equity_risk_premium is not None else "Included in provided WACC",
                "ERP Source": erp_source,
                "ERP Market Series": erp_diagnostics.get("source", "Provided ERP"),
                "ERP Lookback": erp_diagnostics.get("period", "Provided ERP"),
                "ERP Monthly Observations": erp_diagnostics.get("observations", "N/A"),
                "Geometric ERP Diagnostic": erp_diagnostics.get("geometric_erp", "N/A"),
                "Median ERP Diagnostic": erp_diagnostics.get("median_erp", "N/A"),
                "Annualized Market Volatility": erp_diagnostics.get("annualized_volatility", "N/A"),
                "ERP Validation Note": erp_diagnostics.get("error", "Historical ERP accepted"),
                "Cost of Equity": cost_of_equity if cost_of_equity is not None else "Included in provided WACC",
                "Pre-tax Cost of Debt": cost_of_debt if cost_of_debt is not None else "Included in provided WACC",
                "Cost of Debt Source": cost_of_debt_source,
                "Equity Weight": equity_weight if equity_weight is not None else "Included in provided WACC",
                "Debt Weight": debt_weight if debt_weight is not None else "Included in provided WACC",
                "Market Capitalization Used": market_cap if market_cap is not None else "N/A",
                "Gross Debt Used": total_debt if total_debt is not None else "N/A",
                "Tax Rate": tax_rate,
                "Tax Source": tax_source,
                "Operating Driver Basis": (
                    "Original ERA benchmark: D&A 3.0% of revenue; tax 25.0%; NWC 2.0% of revenue; sales-to-capital 2.0x"
                    if assumptions.get("use_original_era_dcf")
                    else "Company historical operating drivers where available"
                ),
                "D&A % Revenue": da_pct_revenue,
                "D&A Source": da_source,
                "NWC % Revenue": nwc_pct_revenue,
                "NWC Source": nwc_source,
                "Sales-to-Capital": sales_to_capital,
                "Sales-to-Capital Source": stc_source,
                "Capex % Revenue": capex_pct_revenue if capex_pct_revenue is not None else "Sales-to-capital method",
                "Capex Source": capex_source,
                "Capex Use in DCF": (
                    "Classic FCFF: maintenance plus growth capex using the original 2.0x sales-to-capital benchmark; change in NWC is deducted separately"
                    if assumptions.get("use_original_era_dcf")
                    else "Classic FCFF: maintenance plus growth capex, with a 75% historical capex/revenue floor; change in NWC is deducted separately"
                ),
                "Implied Return on New Capital": implied_return_on_new_capital,
                "First-Year Reinvestment Rate": first_year_reinvestment_rate,
                "Reinvestment Economics Quality": reinvestment_quality,
                "Latest EBITDA Margin": latest_ebitda_margin,
                "Target EBITDA Margin": target_ebitda_margin,
                "Explicit Forecast Value": explicit_forecast_value,
                "Present Value of Terminal Value": present_value_terminal,
                "Terminal Value Share": terminal_value_share,
                "WACC-Terminal Growth Spread": wacc_terminal_spread,
                "Net Debt Used": net_debt,
                "Net Debt Source": net_debt_source,
                "Validation Status": "FAIL" if validation_failed else "PASS",
                "Validation Warnings": validation_warnings or ["None"],
            },
            confidence=dcf_confidence,
            description=f"Driver-based FCFF DCF using {wacc*100:.1f}% WACC and {terminal_growth*100:.1f}% terminal growth",
            eligible_for_synthesis=not validation_failed,
            method_fit_score=dcf_method_fit if not validation_failed else 0.0,
            exclusion_reason="; ".join(validation_warnings) if validation_failed else "",
            weight_reason=weight_reason,
            weight_factors=weight_factors,
        )

        self.valuation_results.append(result)
        logger.info(f"✅ DCF valuation: ₹{target_price:.2f}")
        return result

    def generate_football_field_data(self) -> Dict[str, Dict]:
        """
        生成足球场图数据

        Returns:
            估值方法和区间字典
        """
        if not self.valuation_results:
            # 运行所有估值方法
            self.calculate_ev_ebitda_valuation()
            self.calculate_dcf_valuation()

        football_data = {}
        for result in self.valuation_results:
            if result.method == 'Peer Comparison':
                continue
            if result.target_price > 0:
                football_data[result.method] = {
                    'low': result.low_estimate,
                    'mid': result.target_price,
                    'high': result.high_estimate
                }

        # 添加当前价格
        if self.current_price > 0:
            football_data['current_price'] = self.current_price

        return football_data

    def synthesize_valuation(self) -> Dict:
        """
        综合多种估值方法得出结论

        Returns:
            综合估值结果
        """
        logger.info("Synthesizing valuation results...")

        if not self.valuation_results:
            self.calculate_ev_ebitda_valuation()
            self.calculate_pe_valuation()
            self.calculate_dcf_valuation()

        # A method must pass both the applicability gate and its calculation
        # validation. Confidence alone never makes an unsuitable method valid.
        active_methods = {"DCF", "P/E", "EV/EBITDA"}
        candidate_results = [
            r for r in self.valuation_results
            if r.method in active_methods
            and r.target_price > 0
            and r.confidence > 0
            and r.eligible_for_synthesis
            and r.method_fit_score > 0
        ]

        # Post-model market-plausibility circuit breaker.  Current price is
        # never used to calculate a target, confidence score, method-fit score,
        # or raw weight.  It is used only after each method has finished to
        # prevent a single extreme, uncorroborated estimate from distorting an
        # automated public-demo synthesis.
        market_filter_notes = []
        if self.current_price and self.current_price > 0:
            for result in list(candidate_results):
                deviation = (result.target_price / self.current_price) - 1.0
                if abs(deviation) <= 0.60:
                    continue
                corroborated = any(
                    other is not result
                    and other.target_price > 0
                    and (
                        max(other.target_price, result.target_price)
                        / min(other.target_price, result.target_price)
                    ) <= 1.25
                    for other in candidate_results
                )
                if corroborated:
                    continue

                reason = (
                    "Uncorroborated market-plausibility outlier: "
                    f"{result.method} target ₹{result.target_price:,.2f} is "
                    f"{deviation:+.1%} versus current price ₹{self.current_price:,.2f}, "
                    "and no second eligible method is within 25% of this estimate. "
                    "The result is retained for diagnostics but receives zero synthesis weight."
                )
                result.eligible_for_synthesis = False
                result.exclusion_reason = reason
                result.weight_reason = (
                    "Zero weight under the post-model market-plausibility circuit breaker; "
                    "current price did not alter the calculated target."
                )
                result.assumptions["Market Plausibility Status"] = "EXCLUDED FROM SYNTHESIS"
                result.assumptions["Market Price Diagnostic"] = self.current_price
                result.assumptions["Target / Current Price"] = result.target_price / self.current_price
                warnings = result.assumptions.get("Validation Warnings", [])
                if not isinstance(warnings, list):
                    warnings = [warnings]
                warnings = [warning for warning in warnings if warning and warning != "None"]
                result.assumptions["Validation Warnings"] = [*warnings, reason]
                market_filter_notes.append(reason)

        valid_results = [
            result for result in candidate_results if result.eligible_for_synthesis
        ]
        raw_weights = {
            id(r): r.confidence * r.method_fit_score
            for r in valid_results
        }
        total_weight = sum(raw_weights.values())

        excluded_results = [
            {
                "method": r.method,
                "reason": r.exclusion_reason or "; ".join(
                    r.assumptions.get("Exclusion Reasons", [])
                    if isinstance(r.assumptions.get("Exclusion Reasons", []), list)
                    else [str(r.assumptions.get("Exclusion Reasons", "Not eligible"))]
                ),
                "normalized_weight": 0.0,
                "weight_reason": "Zero weight because the method failed its suitability or evidence gate.",
            }
            for r in self.valuation_results
            if not r.eligible_for_synthesis or r.target_price <= 0
            if r.method.split(" — ")[0] in active_methods or r.method == "Valuation Applicability Notice"
        ]

        if total_weight == 0:
            return {
                'target_price': 0,
                'range': (0, 0),
                'methods_used': 0,
                'individual_results': [],
                'excluded_methods': excluded_results,
                'overall_confidence': 0.0,
                'synthesis_status': 'NO ELIGIBLE METHODS',
                'directional_rating_eligible': False,
                'market_plausibility_notes': market_filter_notes,
            }

        weighted_price = sum(r.target_price * raw_weights[id(r)] for r in valid_results) / total_weight
        weighted_low = sum(r.low_estimate * raw_weights[id(r)] for r in valid_results) / total_weight
        weighted_high = sum(r.high_estimate * raw_weights[id(r)] for r in valid_results) / total_weight

        normalized = [raw_weights[id(r)] / total_weight for r in valid_results]
        ranked_results = sorted(valid_results, key=lambda result: raw_weights[id(result)], reverse=True)
        if len(ranked_results) == 1:
            rank_labels = {id(ranked_results[0]): "Only eligible method"}
        else:
            rank_labels = {id(result): "Middle weight" for result in ranked_results}
            rank_labels[id(ranked_results[0])] = "Highest weight"
            rank_labels[id(ranked_results[-1])] = "Lowest weight"
        quality_confidence = sum(r.confidence * weight for r, weight in zip(valid_results, normalized))
        diversity_factor = {1: 0.65, 2: 0.85}.get(len(valid_results), 1.0)
        dispersion = (
            float(np.std([r.target_price for r in valid_results], ddof=0) / weighted_price)
            if len(valid_results) > 1 and weighted_price > 0 else 0.0
        )
        agreement_factor = max(0.60, 1.0 - dispersion)
        overall_confidence = quality_confidence * diversity_factor * agreement_factor

        disagreement_review = len(valid_results) > 1 and dispersion > 0.35
        synthesized_upside = (
            (weighted_price / self.current_price) - 1.0
            if self.current_price and self.current_price > 0 else 0.0
        )
        material_market_divergence = (
            self.current_price and self.current_price > 0
            and abs(synthesized_upside) >= 0.35
        )
        extreme_market_divergence = (
            self.current_price and self.current_price > 0
            and abs(synthesized_upside) >= 0.50
        )
        if material_market_divergence:
            market_filter_notes.append(
                f"Synthesized target is {synthesized_upside:+.1%} versus current price; "
                + (
                    "directional rating withheld pending market-price, share-count, currency, "
                    "corporate-action, and valuation-input verification."
                    if extreme_market_divergence else
                    "material divergence disclosed for verification."
                )
            )
        directional_rating_eligible = not disagreement_review and not extreme_market_divergence
        synthesis = {
            'target_price': weighted_price,
            'range': (weighted_low, weighted_high),
            'methods_used': len(valid_results),
            'current_price': self.current_price,
            'upside': synthesized_upside * 100,
            'individual_results': [
                {
                    'method': r.method,
                    'target': r.target_price,
                    'range': (r.low_estimate, r.high_estimate),
                    'confidence': r.confidence,
                    'method_fit_score': r.method_fit_score,
                    'raw_weight': raw_weights[id(r)],
                    'normalized_weight': raw_weights[id(r)] / total_weight,
                    'weight_factors': r.weight_factors,
                    'weight_reason': r.weight_reason,
                    'synthesis_weight_reason': (
                        f"{rank_labels[id(r)]}: normalized from {r.method_fit_score:.0%} method fit "
                        f"× {r.confidence:.0%} evidence quality. {r.weight_reason}"
                    ),
                }
                for r in valid_results
            ],
            'excluded_methods': excluded_results,
            'overall_confidence': overall_confidence,
            'method_dispersion': dispersion,
            'synthesis_status': (
                'METHOD DISAGREEMENT — REVIEW' if disagreement_review else
                'EXTREME MARKET DIVERGENCE — REVIEW' if extreme_market_divergence else
                'MATERIAL MARKET DIVERGENCE — VERIFY' if material_market_divergence else
                'SINGLE-METHOD EVIDENCE' if len(valid_results) == 1 else
                'MULTI-METHOD TRIANGULATION'
            ),
            'directional_rating_eligible': directional_rating_eligible,
            'market_plausibility_notes': market_filter_notes,
            'market_plausibility_filter': {
                'individual_method_threshold': 'absolute deviation greater than 60%',
                'corroboration_threshold': 'second eligible method within 25%',
                'synthesis_warning_threshold': 'absolute deviation at least 35%',
                'rating_hold_threshold': 'absolute deviation at least 50%',
                'current_price_used_to_calculate_targets_or_raw_weights': False,
            },
            'weight_total': 1.0,
            'weight_formula': (
                'Normalized method fit × evidence quality. Current price never changes a target or raw weight; '
                'it is used only after valuation as a disclosed market-plausibility exclusion/review circuit breaker.'
            ),
        }

        logger.info(f"✅ Synthesized target price: ₹{weighted_price:.2f} "
                   f"(Range: ₹{synthesis['range'][0]:.2f} - ₹{synthesis['range'][1]:.2f})")

        return synthesis

    def explain_valuation_differences(self) -> str:
        """
        解释不同估值方法的差异

        Returns:
            差异解释文本
        """
        if len(self.valuation_results) < 2:
            return "Insufficient valuation methods for comparison."

        prices = [
            (r.method, r.target_price)
            for r in self.valuation_results
            if r.method != 'Peer Comparison' and r.target_price > 0
        ]
        if len(prices) < 2:
            return "Insufficient valid valuations for comparison."

        prices.sort(key=lambda x: x[1])
        lowest = prices[0]
        highest = prices[-1]

        diff_pct = ((highest[1] - lowest[1]) / lowest[1]) * 100 if lowest[1] > 0 else 0

        explanation_parts = [
            f"## Valuation Method Comparison\n",
            f"The valuation analysis reveals a range of ₹{lowest[1]:.2f} to ₹{highest[1]:.2f}, "
            f"representing a {diff_pct:.1f}% spread between methods.\n",
            f"\n### Key Differences:\n",
            f"- **{lowest[0]}** provides the most conservative estimate at ₹{lowest[1]:.2f}",
            f"- **{highest[0]}** suggests the highest value at ₹{highest[1]:.2f}",
        ]

        # 添加方法特定说明
        for result in self.valuation_results:
            if result.method == 'Peer Comparison':
                continue
            if result.target_price > 0:
                explanation_parts.append(f"\n**{result.method}**: {result.description}")

        # 综合建议
        synthesis = self.synthesize_valuation()
        explanation_parts.append(f"\n### Synthesis:")
        explanation_parts.append(f"Weighted average target price: ₹{synthesis['target_price']:.2f}")
        if synthesis['upside'] != 0:
            direction = "upside" if synthesis['upside'] > 0 else "downside"
            explanation_parts.append(f"Implied {direction}: {abs(synthesis['upside']):.1f}%")

        return "\n".join(explanation_parts)


def create_valuation_engine(financial_data: Dict, peer_data: Dict = None) -> ValuationEngine:
    """创建估值引擎实例"""
    return ValuationEngine(financial_data, peer_data)


if __name__ == "__main__":
    print("Valuation Engine Module")
    print("Supported Methods:")
    print("- EV/EBITDA Multiple")
    print("- DCF (Simplified)")
    print("Features:")
    print("- Football field chart data")
    print("- Valuation synthesis")
    print("- Difference explanation")
