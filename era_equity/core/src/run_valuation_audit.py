#!/usr/bin/env python
"""Run the three active valuation methods without generating report narratives."""

import argparse
import json
import os
from typing import Dict, Optional

import pandas as pd

from modules.valuation_engine import ValuationEngine


def _read_csv(analysis_dir: str, filename: str, required: bool = True) -> pd.DataFrame:
    path = os.path.join(analysis_dir, filename)
    if not os.path.exists(path):
        if required:
            raise FileNotFoundError(f"Required valuation input is missing: {path}")
        return pd.DataFrame()
    return pd.read_csv(path)


def _latest_row(frame: pd.DataFrame) -> pd.Series:
    if frame.empty:
        return pd.Series(dtype=object)
    if "year" in frame.columns:
        years = pd.to_numeric(frame["year"], errors="coerce")
        if years.notna().any():
            return frame.loc[years.idxmax()]
    if "date" in frame.columns:
        dates = pd.to_datetime(frame["date"], errors="coerce")
        if dates.notna().any():
            return frame.loc[dates.idxmax()]
    return frame.iloc[-1]


def _first_number(row: pd.Series, columns) -> Optional[float]:
    for column in columns:
        if column not in row.index:
            continue
        value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
        if pd.notna(value):
            return float(value)
    return None


def _build_peer_data(
    ev_frame: pd.DataFrame,
    pe_frame: pd.DataFrame,
    diagnostics: pd.DataFrame,
) -> Dict[str, Dict]:
    latest_ev = _latest_row(ev_frame)
    latest_pe = _latest_row(pe_frame)
    peer_data: Dict[str, Dict] = {}
    tickers = {
        str(column)
        for frame in (ev_frame, pe_frame)
        for column in frame.columns
        if str(column).lower() != "year"
    }
    for ticker in sorted(tickers):
        record = peer_data.setdefault(ticker, {})
        if ticker in latest_ev.index and pd.notna(latest_ev[ticker]):
            record["ev_ebitda"] = float(latest_ev[ticker])
            record["ev_ebitda_basis"] = "trailing"
        if ticker in latest_pe.index and pd.notna(latest_pe[ticker]):
            record["forward_pe"] = float(latest_pe[ticker])
        if not diagnostics.empty and "ticker" in diagnostics.columns:
            rows = diagnostics[diagnostics["ticker"].astype(str).eq(ticker)]
            if not rows.empty:
                record["sector"] = rows.iloc[-1].get("sector")
                record["industry"] = rows.iloc[-1].get("industry")
    return peer_data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit DCF, forward P/E, EV/EBITDA, and synthesis weights."
    )
    parser.add_argument("--company-ticker", required=True)
    parser.add_argument("--company-name", required=True)
    parser.add_argument("--analysis-dir", required=True)
    parser.add_argument("--output-file", default=None)
    args = parser.parse_args()

    analysis = _read_csv(args.analysis_dir, "financial_metrics_and_forecasts.csv")
    income = _read_csv(args.analysis_dir, "income_statement_raw_data.csv")
    balance = _read_csv(args.analysis_dir, "balance_sheet_raw_data.csv")
    cash_flow = _read_csv(args.analysis_dir, "cash_flow_raw_data.csv")
    key_metrics = _read_csv(args.analysis_dir, "key_metrics_raw_data.csv", required=False)
    peer_ev = _read_csv(args.analysis_dir, "peer_ev_ebitda_comparison.csv")
    peer_pe = _read_csv(args.analysis_dir, "peer_forward_pe_comparison.csv")
    peer_diagnostics = _read_csv(
        args.analysis_dir, "peer_forward_pe_comparison_diagnostics.csv"
    )

    peer_data = _build_peer_data(peer_ev, peer_pe, peer_diagnostics)
    latest_balance = _latest_row(balance)
    latest_key_metrics = _latest_row(key_metrics)
    target_diagnostics = peer_diagnostics[
        peer_diagnostics["ticker"].astype(str).str.upper().eq(args.company_ticker.upper())
    ]
    target_row = target_diagnostics.iloc[-1] if not target_diagnostics.empty else pd.Series(dtype=object)

    shares = _first_number(
        latest_balance,
        ["Ordinary Shares Number", "Share Issued"],
    )
    total_debt = _first_number(latest_balance, ["Total Debt", "totalDebt"])
    cash = _first_number(
        latest_balance,
        [
            "Cash Cash Equivalents And Short Term Investments",
            "Cash And Cash Equivalents",
            "Cash Financial",
        ],
    )
    current_price = _first_number(target_row, ["current_price"])
    if current_price is None:
        market_cap_for_price = _first_number(latest_key_metrics, ["marketCap"])
        if market_cap_for_price is not None and shares and shares > 0:
            current_price = market_cap_for_price / shares

    financial_data = {
        "analysis": analysis,
        "key_metrics": key_metrics,
        "income_statement": income,
        "balance_sheet": balance,
        "cash_flow": cash_flow,
        "wacc_income_statement": income,
        "wacc_balance_sheet": balance,
        "company_ticker": args.company_ticker,
        "company_name": args.company_name,
        "sector": target_row.get("sector"),
        "industry": target_row.get("industry"),
        "business_summary": f"{args.company_name}; {target_row.get('industry', '')}",
        "shares_outstanding": shares,
        "total_debt": total_debt,
        "cash_and_equivalents": cash,
        "market_cap": _first_number(latest_key_metrics, ["marketCap"]),
        "current_price": current_price or 0.0,
        "benchmark_ticker": "^NSEI",
        "ev_ebitda_multiple_basis": "trailing",
        "ev_ebitda_multiple_basis_source": (
            "Yahoo Finance current enterpriseToEbitda observations"
        ),
    }

    engine = ValuationEngine(financial_data, peer_data)
    applicability = engine.assess_valuation_applicability()
    if applicability["standard_valuation_applicable"]:
        for method, calculator in (
            ("EV/EBITDA", engine.calculate_ev_ebitda_valuation),
            ("P/E", engine.calculate_pe_valuation),
            ("DCF", engine.calculate_dcf_valuation),
        ):
            decision = applicability["methods"].get(method, {})
            if decision.get("eligible"):
                calculator()
            else:
                engine.add_method_exclusion(method, decision)
    else:
        engine.add_applicability_notice(applicability)

    synthesis = engine.synthesize_valuation()
    payload = {
        "company_ticker": args.company_ticker,
        "company_name": args.company_name,
        "method_policy": "DCF + forward P/E + EV/EBITDA; SOTP disabled",
        "synthesis": synthesis,
        "methods": [result.__dict__ for result in engine.valuation_results],
    }
    output_file = args.output_file or os.path.join(args.analysis_dir, "valuation_audit.json")
    with open(output_file, "w", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            indent=2,
            ensure_ascii=False,
            default=lambda value: value.item() if hasattr(value, "item") else str(value),
        )

    print("\nVALUATION AUDIT SUMMARY")
    for result in engine.valuation_results:
        if result.target_price > 0 and result.eligible_for_synthesis:
            print(
                f"PASS {result.method}: ₹{result.target_price:,.2f} "
                f"(₹{result.low_estimate:,.2f}-₹{result.high_estimate:,.2f}); "
                f"fit {result.method_fit_score:.0%}; evidence {result.confidence:.0%}"
            )
            print(f"  {result.weight_reason}")
        else:
            print(f"EXCLUDED {result.method}: {result.exclusion_reason}")
    if synthesis.get("target_price"):
        print(
            f"SYNTHESIS: ₹{synthesis['target_price']:,.2f} "
            f"(₹{synthesis['range'][0]:,.2f}-₹{synthesis['range'][1]:,.2f})"
        )
        print(
            f"  Status: {synthesis.get('synthesis_status', 'N/A')}; "
            f"method dispersion {synthesis.get('method_dispersion', 0):.1%}; "
            f"directional rating eligible: "
            f"{'YES' if synthesis.get('directional_rating_eligible', True) else 'NO'}"
        )
        for item in synthesis.get("individual_results", []):
            print(
                f"  {item['method']}: {item['normalized_weight']:.1%} — "
                f"{item['synthesis_weight_reason']}"
            )
    print(f"AUDIT FILE: {output_file}")


if __name__ == "__main__":
    main()
