#!/usr/bin/env python
# coding: utf-8

import argparse
import json
import os
import re
import pandas as pd
from datetime import datetime
import pytz

EASTERN_TZ = pytz.timezone('America/New_York')

from modules.common_utils import load_config, get_api_key
from modules.report_data_loader import load_analysis_csv, load_text_from_file
from modules.html_renderer import render_html_report, render_combined_html_report, HTML_TEMPLATE_PAGE_1, HTML_TEMPLATE_PAGE_2_FINANCIAL_SUMMARY, HTML_TEMPLATE_PAGE_3_PEER_COMPARISON, HTML_TEMPLATE_PAGE_4_SENSITIVITY_CATALYST, HTML_TEMPLATE_PAGE_5_NEWS_CHARTS, HTML_TEMPLATE_COMBINED, format_dataframe_to_html_table
from modules.html_template_era import render_professional_html_report
from modules.chart_generator import (
    generate_revenue_ebitda_chart, 
    generate_ev_ebitda_peer_chart, 
    generate_eps_pe_chart,
    # 高级图表函数
    generate_stock_price_chart,
    generate_financial_radar_chart,
    generate_time_series_chart,
    generate_sensitivity_heatmap,
    generate_technical_indicators_chart,
    generate_valuation_waterfall_chart,
    generate_quarterly_comparison_chart,
    generate_cash_flow_chart
)
from modules.market_data_api import get_comprehensive_company_metrics, get_technical_indicators

# Import the single, unified text generation function
from modules.text_generator_agents import generate_text_section

# 新增模块导入
from modules.enhanced_chart_generator import EnhancedChartGenerator, ChartConfig
from modules.valuation_engine import ValuationEngine
from modules.report_structure import ReportStructureManager
def clean_display_value(value, fallback: str = "-") -> str:
    if value is None:
        return fallback
    try:
        if pd.isna(value):
            return fallback
    except Exception:
        pass
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "n/a", "na"}:
        return fallback
    return text


def format_inr_amount(value, decimals: int = 2) -> str:
    try:
        value = float(value)
    except Exception:
        return clean_display_value(value)

    abs_value = abs(value)

    # Indian equity research style: use lakh crore / crore instead of tn / bn.
    if abs_value >= 1e12:
        return f"₹{value / 1e12:,.2f} lakh cr"
    if abs_value >= 1e7:
        return f"₹{value / 1e7:,.0f} cr"
    if abs_value >= 1e5:
        return f"₹{value / 1e5:,.0f} lakh"
    return f"₹{value:,.0f}"


def format_inr_price(value) -> str:
    try:
        return f"₹{float(value):,.0f}"
    except Exception:
        return clean_display_value(value)


def _analysis_metric_value(analysis_df, metric, period, percentage=False):
    """Read one authoritative metric from the report model table."""
    if analysis_df is None or analysis_df.empty or period not in analysis_df.columns:
        return None
    metric_column = "metrics" if "metrics" in analysis_df.columns else analysis_df.columns[0]
    row = analysis_df[analysis_df[metric_column].astype(str).str.strip() == metric]
    if row.empty:
        return None
    value = row.iloc[0][period]
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    try:
        text = str(value).strip().replace(",", "")
        has_percent = text.endswith("%")
        number = float(text.rstrip("%"))
        if percentage and (has_percent or abs(number) > 1):
            number /= 100
        return number
    except (TypeError, ValueError):
        return None


def _derive_investment_view(upside, synthesis=None):
    """Derive a view only when the valuation range supports the direction."""
    synthesis = synthesis or {}
    current_price = float(synthesis.get("current_price") or 0)
    valuation_range = synthesis.get("range") or (0, 0)
    try:
        low, high = (float(valuation_range[0]), float(valuation_range[1]))
    except (TypeError, ValueError, IndexError):
        low, high = 0.0, 0.0

    # A midpoint alone is not enough for a directional rating. If the current
    # price lies inside the modeled range, the evidence does not clear a margin
    # of safety and the report remains neutral.
    if current_price > 0 and low > 0 and high > 0 and low <= current_price <= high:
        return "HOLD"
    if upside >= 20:
        return "BUY" if low > current_price > 0 else "OUTPERFORM"
    if upside >= 10:
        return "OUTPERFORM" if low > current_price > 0 else "HOLD"
    if upside >= -10:
        return "HOLD"
    if upside >= -20:
        return "UNDERPERFORM" if 0 < high < current_price else "HOLD"
    return "SELL" if 0 < high < current_price else "UNDERPERFORM"


def build_post_valuation_investment_thesis(existing_thesis, company_name, analysis_df, synthesis):
    """Create a three-sentence thesis after authoritative valuation is available.

    The pre-valuation AI output contributes only the company-specific opening
    sentence. Forecast and recommendation sentences are rebuilt from the model
    table and completed valuation engine, preventing stale P/E or target-price
    claims from conflicting with the report header.
    """
    import re

    cleaned = " ".join(str(existing_thesis or "").split())
    sentences = [item.strip() for item in re.split(r"(?<=[.!?])\s+", cleaned) if item.strip()]
    if len(sentences) >= 2 and re.search(r"\b(?:Ltd|Limited|Inc|Corp|Co)\.$", sentences[0], re.IGNORECASE):
        sentences = [f"{sentences[0]} {sentences[1]}"] + sentences[2:]
    opening = sentences[0] if sentences else f"{company_name} is assessed using its reported financial profile and operating model."
    if not opening.endswith((".", "!", "?")):
        opening += "."

    actual_periods = sorted(
        [str(column) for column in analysis_df.columns if str(column).endswith("A")],
        key=lambda label: int(re.sub(r"\D", "", label) or 0),
    )
    estimate_periods = sorted(
        [str(column) for column in analysis_df.columns if str(column).endswith("E")],
        key=lambda label: int(re.sub(r"\D", "", label) or 0),
    )

    forecast_sentence = "The operating forecast should be interpreted using the financial estimates presented in this report."
    if actual_periods and estimate_periods:
        latest_actual = actual_periods[-1]
        final_estimate = estimate_periods[-1]
        latest_revenue = _analysis_metric_value(analysis_df, "Revenue", latest_actual)
        final_revenue = _analysis_metric_value(analysis_df, "Revenue", final_estimate)
        latest_margin = _analysis_metric_value(analysis_df, "EBITDA Margin", latest_actual, percentage=True)
        final_margin = _analysis_metric_value(analysis_df, "EBITDA Margin", final_estimate, percentage=True)
        year_span = int(re.sub(r"\D", "", final_estimate)) - int(re.sub(r"\D", "", latest_actual))

        forecast_parts = []
        if latest_revenue and final_revenue and latest_revenue > 0 and year_span > 0:
            revenue_cagr = (final_revenue / latest_revenue) ** (1 / year_span) - 1
            forecast_parts.append(
                f"revenue is estimated to grow at a {revenue_cagr * 100:.1f}% CAGR from "
                f"{latest_actual} to {final_estimate}"
            )
        if latest_margin is not None and final_margin is not None:
            margin_change_bps = (final_margin - latest_margin) * 10000
            if abs(margin_change_bps) <= 25:
                margin_description = "remain broadly stable"
            elif margin_change_bps > 0:
                margin_description = "expand"
            else:
                margin_description = "compress"
            forecast_parts.append(
                f"EBITDA margin is estimated to {margin_description} from "
                f"{latest_margin * 100:.1f}% to {final_margin * 100:.1f}%"
            )
        if forecast_parts:
            forecast_sentence = "The model indicates " + ", while ".join(forecast_parts) + "."

    target_price = float(synthesis.get("target_price") or 0)
    current_price = float(synthesis.get("current_price") or 0)
    upside = float(synthesis.get("upside") or 0)
    direction = "upside" if upside >= 0 else "downside"
    view = _derive_investment_view(upside, synthesis)
    valuation_sentence = (
        f"The {format_inr_price(target_price)} target price versus the current price of "
        f"{format_inr_price(current_price)} implies {abs(upside):.1f}% {direction}, supporting a {view} rating."
    )

    return " ".join([opening, forecast_sentence, valuation_sentence])


def normalize_rating(value) -> str:
    text = clean_display_value(value)
    return text.replace("_", " ").upper() if text != "-" else text


def format_percent_value(value, decimals: int = 1) -> str:
    try:
        v = float(value)
        if abs(v) <= 1:
            v *= 100
        return f"{v:.{decimals}f}%"
    except Exception:
        return clean_display_value(value)


def format_report_cell(value) -> str:
    if value is None:
        return "-"
    try:
        if pd.isna(value):
            return "-"
    except Exception:
        pass
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in {"", "nan", "none", "n/a", "na"}:
            return "-"
        if text.endswith("%") or text.endswith("x"):
            return text
        try:
            value = float(text.replace(",", ""))
        except Exception:
            return text
    if isinstance(value, (int, float)):
        if abs(float(value)) >= 1e7:
            return format_inr_amount(value)
        return f"{float(value):,.1f}"
    return clean_display_value(value)


def build_public_financial_tables(analysis_csv_path: str, analysis_df: pd.DataFrame) -> dict:
    """Build concise public-report tables from the model and adjacent raw statements.

    Forecast rows come only from ``financial_metrics_and_forecasts.csv``. The
    three accounting statements remain historical unless the model explicitly
    supplies forecast line items, preventing unsupported estimates from being
    presented as analyst forecasts.
    """
    unavailable = "<p class='body-text'>Data not available for this statement.</p>"
    tables = {
        "financial_forecast_table_html": unavailable,
        "income_statement_table_html": unavailable,
        "balance_sheet_table_html": unavailable,
        "cash_flow_table_html": unavailable,
    }

    def _period_sort_key(label):
        match = re.search(r"(\d{4})", str(label))
        return int(match.group(1)) if match else 0

    def _format_number(value, kind="money"):
        try:
            if value is None or pd.isna(value):
                return "-"
        except Exception:
            pass
        if kind == "text":
            return clean_display_value(value)
        try:
            number = float(str(value).replace(",", "").replace("%", ""))
        except (TypeError, ValueError):
            return clean_display_value(value)
        if kind == "percent":
            return f"{number:.1f}%"
        if kind == "per_share":
            return f"{number:,.2f}"
        number_crore = number / 1e7
        return f"({abs(number_crore):,.0f})" if number_crore < 0 else f"{number_crore:,.0f}"

    # Model forecast table: latest three actual periods plus first three estimates.
    if analysis_df is not None and not analysis_df.empty and "metrics" in analysis_df.columns:
        actual_periods = sorted(
            [str(col) for col in analysis_df.columns if str(col).endswith("A")],
            key=_period_sort_key,
        )[-3:]
        estimate_periods = sorted(
            [str(col) for col in analysis_df.columns if str(col).endswith("E")],
            key=_period_sort_key,
        )[:3]
        periods = actual_periods + estimate_periods
        forecast_specs = [
            ("Revenue", "money"),
            ("Revenue Growth", "text"),
            ("EBITDA", "money"),
            ("EBITDA Margin", "text"),
            ("Contribution Margin", "text"),
            ("SG&A Margin", "text"),
            ("EPS", "per_share"),
        ]
        forecast_rows = []
        forecast_labels = []
        for label, kind in forecast_specs:
            row = analysis_df[analysis_df["metrics"].astype(str).str.strip().eq(label)]
            if row.empty:
                continue
            values = [_format_number(row.iloc[0].get(period), kind) for period in periods]
            if any(value != "-" for value in values):
                forecast_labels.append(label)
                forecast_rows.append(values)
        if forecast_rows and periods:
            forecast_df = pd.DataFrame(forecast_rows, index=forecast_labels, columns=periods)
            forecast_df.index.name = "Metric"
            tables["financial_forecast_table_html"] = format_dataframe_to_html_table(
                forecast_df, table_id="era-financial-forecast"
            )

    base_dir = os.path.dirname(analysis_csv_path or "")

    def _read_statement(candidates):
        for filename in candidates:
            path = os.path.join(base_dir, filename)
            if not os.path.exists(path):
                continue
            try:
                frame = pd.read_csv(path)
            except Exception as exc:
                print(f"Warning: Could not read {path}: {exc}")
                continue
            if "year" not in frame.columns and "date" in frame.columns:
                frame["year"] = pd.to_datetime(frame["date"], errors="coerce").dt.year
            if "year" in frame.columns:
                frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
                frame = frame.dropna(subset=["year"]).copy()
                frame["year"] = frame["year"].astype(int)
                return frame.sort_values("year")
        return pd.DataFrame()

    def _first_available(row, aliases):
        for alias in aliases:
            if alias in row.index:
                value = row.get(alias)
                try:
                    if pd.isna(value):
                        continue
                except Exception:
                    pass
                return value
        return None

    def _statement_html(frame, specs, table_id):
        if frame is None or frame.empty or "year" not in frame.columns:
            return unavailable
        years = sorted(frame["year"].dropna().astype(int).unique())[-4:]
        labels = []
        rows = []
        for label, aliases, kind in specs:
            values = []
            for year in years:
                match = frame[frame["year"] == year]
                raw_value = _first_available(match.iloc[0], aliases) if not match.empty else None
                values.append(_format_number(raw_value, kind))
            if any(value != "-" for value in values):
                labels.append(label)
                rows.append(values)
        if not rows:
            return unavailable
        statement_df = pd.DataFrame(rows, index=labels, columns=[f"{year}A" for year in years])
        statement_df.index.name = "Line Item"
        return format_dataframe_to_html_table(statement_df, table_id=table_id)

    income_df = _read_statement(["income_statement_raw_data.csv"])
    balance_df = _read_statement(["balance_sheet_raw_data.csv", "balance_sheet_statement_raw_data.csv"])
    cash_flow_df = _read_statement(["cash_flow_raw_data.csv", "cash_flow_statement_raw_data.csv"])

    tables["income_statement_table_html"] = _statement_html(
        income_df,
        [
            ("Revenue", ["Total Revenue", "Operating Revenue", "Revenue"], "money"),
            ("Gross Profit", ["Gross Profit"], "money"),
            ("EBITDA", ["EBITDA", "Normalized EBITDA"], "money"),
            ("Depreciation and Amortization", ["Reconciled Depreciation", "Depreciation And Amortization"], "money"),
            ("EBIT", ["EBIT", "Operating Income"], "money"),
            ("Interest Expense", ["Interest Expense", "Interest Expense Non Operating"], "money"),
            ("Profit Before Tax", ["Pretax Income"], "money"),
            ("Tax Provision", ["Tax Provision"], "money"),
            ("Net Income to Common", ["Net Income Common Stockholders", "Net Income"], "money"),
            ("Diluted EPS", ["Diluted EPS", "Basic EPS"], "per_share"),
        ],
        "era-income-statement",
    )
    tables["balance_sheet_table_html"] = _statement_html(
        balance_df,
        [
            ("Total Assets", ["Total Assets"], "money"),
            ("Net Property, Plant and Equipment", ["Net PPE"], "money"),
            ("Goodwill and Intangibles", ["Goodwill And Other Intangible Assets"], "money"),
            ("Inventory", ["Inventory"], "money"),
            ("Accounts Receivable", ["Accounts Receivable"], "money"),
            ("Cash and Short-Term Investments", ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"], "money"),
            ("Total Debt", ["Total Debt"], "money"),
            ("Net Debt", ["Net Debt"], "money"),
            ("Total Liabilities", ["Total Liabilities Net Minority Interest"], "money"),
            ("Stockholders' Equity", ["Stockholders Equity", "Common Stock Equity"], "money"),
        ],
        "era-balance-sheet",
    )
    tables["cash_flow_table_html"] = _statement_html(
        cash_flow_df,
        [
            ("Operating Cash Flow", ["Operating Cash Flow"], "money"),
            ("Capital Expenditure", ["Capital Expenditure", "Capital Expenditure Reported"], "money"),
            ("Free Cash Flow", ["Free Cash Flow"], "money"),
            ("Investing Cash Flow", ["Investing Cash Flow"], "money"),
            ("Financing Cash Flow", ["Financing Cash Flow"], "money"),
            ("Cash Dividends Paid", ["Cash Dividends Paid"], "money"),
            ("Change in Cash", ["Changes In Cash"], "money"),
            ("Closing Cash", ["End Cash Position"], "money"),
        ],
        "era-cash-flow",
    )
    return tables

def load_credit_cashflow_metrics_from_csv(file_path: str) -> pd.DataFrame:
    """Load and recompute credit and cash-flow metrics from raw statements when available."""
    if not file_path or not os.path.exists(file_path):
        print(f"Warning: Ratios CSV file not found at {file_path}")
        return pd.DataFrame()

    def _read_adjacent_csv(base_dir: str, filenames: list[str]) -> pd.DataFrame:
        for name in filenames:
            path = os.path.join(base_dir, name)
            if os.path.exists(path):
                try:
                    return pd.read_csv(path)
                except Exception as e:
                    print(f"Warning: Could not read {path}: {e}")
        return pd.DataFrame()

    def _first_valid(row: pd.Series, columns: list[str]):
        for col in columns:
            if col in row.index and pd.notna(row.get(col)):
                return row.get(col)
        return None

    def _safe_div(a, b):
        try:
            if a is None or b is None or pd.isna(a) or pd.isna(b) or float(b) == 0:
                return None
            return float(a) / float(b)
        except Exception:
            return None

    def _fmt_x(value, decimals=2):
        return f"{value:.{decimals}f}x" if value is not None and pd.notna(value) else "-"

    def _fmt_pct(value, decimals=1):
        return f"{value * 100:.{decimals}f}%" if value is not None and pd.notna(value) else "-"

    try:
        ratios_df = pd.read_csv(file_path)
        base_dir = os.path.dirname(file_path)

        balance_df = _read_adjacent_csv(base_dir, ["balance_sheet_raw_data.csv", "balance_sheet_statement_raw_data.csv"])
        income_df = _read_adjacent_csv(base_dir, ["income_statement_raw_data.csv"])
        cashflow_df = _read_adjacent_csv(base_dir, ["cash_flow_raw_data.csv", "cash_flow_statement_raw_data.csv"])

        if 'calendarYear' not in ratios_df.columns:
            if 'year' in ratios_df.columns:
                ratios_df['calendarYear'] = ratios_df['year']
            elif 'date' in ratios_df.columns:
                ratios_df['calendarYear'] = pd.to_datetime(ratios_df['date'], errors='coerce').dt.year
            else:
                print("Warning: No year/calendarYear column found in ratios CSV.")
                return pd.DataFrame()

        for df_name, df in [("balance", balance_df), ("income", income_df), ("cashflow", cashflow_df)]:
            if df is not None and not df.empty and 'year' not in df.columns:
                if 'calendarYear' in df.columns:
                    df['year'] = df['calendarYear']
                elif 'date' in df.columns:
                    df['year'] = pd.to_datetime(df['date'], errors='coerce').dt.year

        ratios_df = ratios_df.sort_values(by='calendarYear').reset_index(drop=True)
        year_cols = sorted([int(y) for y in ratios_df['calendarYear'].dropna().unique()])

        credit_metrics_data = {
            'metrics': [
                'Debt/Equity',
                'Debt/Assets',
                'EBITDA/Int Exp',
                'Net Margin',
                'Current Ratio',
                'Cash Flow to Debt Ratio'
            ]
        }

        for year in year_cols:
            year_str = f"{year}A"
            ratio_row = ratios_df[ratios_df['calendarYear'] == year].iloc[0]

            bs_row = pd.Series(dtype='object')
            if balance_df is not None and not balance_df.empty and 'year' in balance_df.columns:
                match = balance_df[balance_df['year'] == year]
                if not match.empty:
                    bs_row = match.iloc[0]

            inc_row = pd.Series(dtype='object')
            if income_df is not None and not income_df.empty and 'year' in income_df.columns:
                match = income_df[income_df['year'] == year]
                if not match.empty:
                    inc_row = match.iloc[0]

            cf_row = pd.Series(dtype='object')
            if cashflow_df is not None and not cashflow_df.empty and 'year' in cashflow_df.columns:
                match = cashflow_df[cashflow_df['year'] == year]
                if not match.empty:
                    cf_row = match.iloc[0]

            total_debt = _first_valid(bs_row, ['Total Debt', 'totalDebt'])
            total_equity = _first_valid(bs_row, [
                'Stockholders Equity',
                'Total Equity Gross Minority Interest',
                'Common Stock Equity',
                'totalStockholdersEquity',
                'totalEquity'
            ])
            total_assets = _first_valid(bs_row, ['Total Assets', 'totalAssets'])
            current_assets = _first_valid(bs_row, ['Current Assets', 'Total Current Assets', 'totalCurrentAssets'])
            current_liabilities = _first_valid(bs_row, ['Current Liabilities', 'Total Current Liabilities', 'totalCurrentLiabilities'])

            ebitda = _first_valid(inc_row, ['EBITDA', 'ebitda', 'Normalized EBITDA'])
            if ebitda is None:
                ebit = _first_valid(inc_row, ['EBIT', 'Operating Income', 'operatingIncome'])
                depreciation = _first_valid(inc_row, ['Reconciled Depreciation', 'Depreciation And Amortization', 'depreciationAndAmortization'])
                if ebit is not None and depreciation is not None:
                    ebitda = float(ebit) + float(depreciation)

            interest_expense = _first_valid(inc_row, ['Interest Expense', 'Interest Expense Non Operating', 'interestExpense'])
            revenue = _first_valid(inc_row, ['Total Revenue', 'Operating Revenue', 'Revenue', 'revenue'])
            net_income = _first_valid(inc_row, ['Net Income', 'Net Income Common Stockholders', 'netIncome'])
            operating_cf = _first_valid(cf_row, [
                'Operating Cash Flow',
                'Total Cash From Operating Activities',
                'operatingCashFlow',
                'Cash Flow From Continuing Operating Activities'
            ])

            debt_equity = _safe_div(total_debt, total_equity)
            debt_assets = _safe_div(total_debt, total_assets)
            ebitda_interest = _safe_div(ebitda, interest_expense)
            net_margin = _safe_div(net_income, revenue)
            current_ratio = _safe_div(current_assets, current_liabilities)
            cf_to_debt = _safe_div(operating_cf, total_debt)

            # Fallback only when raw statements cannot calculate the metric.
            if debt_equity is None:
                debt_equity = ratio_row.get('debtEquityRatio') if 'debtEquityRatio' in ratio_row.index and pd.notna(ratio_row.get('debtEquityRatio')) else None
                if debt_equity is not None and debt_equity > 5:
                    debt_equity = debt_equity / 100
            if debt_assets is None:
                debt_assets = ratio_row.get('debtRatio') if 'debtRatio' in ratio_row.index and pd.notna(ratio_row.get('debtRatio')) else None
            if ebitda_interest is None:
                ebitda_interest = ratio_row.get('interestCoverage') if 'interestCoverage' in ratio_row.index and pd.notna(ratio_row.get('interestCoverage')) else None
            if net_margin is None:
                margin_col = 'netProfitMargin' if 'netProfitMargin' in ratio_row.index else 'profitMargin'
                net_margin = ratio_row.get(margin_col) if margin_col in ratio_row.index and pd.notna(ratio_row.get(margin_col)) else None
            if current_ratio is None:
                current_ratio = ratio_row.get('currentRatio') if 'currentRatio' in ratio_row.index and pd.notna(ratio_row.get('currentRatio')) else None
            if cf_to_debt is None:
                cf_to_debt = ratio_row.get('cashFlowToDebtRatio') if 'cashFlowToDebtRatio' in ratio_row.index and pd.notna(ratio_row.get('cashFlowToDebtRatio')) else None

            credit_metrics_data[year_str] = [
                _fmt_x(debt_equity, 2),
                _fmt_pct(debt_assets, 1),
                _fmt_x(ebitda_interest, 1),
                _fmt_pct(net_margin, 1),
                _fmt_x(current_ratio, 1),
                _fmt_x(cf_to_debt, 2)
            ]

        return pd.DataFrame(credit_metrics_data)
    except Exception as e:
        print(f"An error occurred while loading credit metrics from CSV: {e}")
        return pd.DataFrame()


def filter_actual_years_only(df: pd.DataFrame) -> pd.DataFrame:
    """Filter DataFrame to include only actual years (ending with 'A'), excluding estimates."""
    if df is None or df.empty:
        return df

    # Get columns that are actual years (ending with 'A') and the metrics column
    actual_year_cols = [col for col in df.columns if isinstance(col, str) and col.endswith('A')]
    if 'metrics' in df.columns:
        cols_to_keep = ['metrics'] + actual_year_cols
    else:
        cols_to_keep = actual_year_cols

    # Filter to only include these columns
    return df[cols_to_keep]


def generate_major_takeaways(analysis_df: pd.DataFrame, company_ticker: str) -> dict:
    """Generate major takeaways from the financial analysis data."""
    takeaways = {}

    try:
        # Get recent years data (only actual years, no estimates)
        year_cols = [col for col in analysis_df.columns if col.endswith('A') and col != 'metrics']
        if len(year_cols) < 2:
            # Return default takeaways if not enough data
            return {
                "revenue_growth_takeaway": f"{company_ticker}'s revenue growth data requires additional analysis.",
                "gross_margin_takeaway": f"{company_ticker}'s gross profit margin trends require further evaluation.",
                "sga_margin_takeaway": f"{company_ticker}'s SG&A expense management efficiency needs assessment.",
                "ebitda_margin_takeaway": f"{company_ticker}'s EBITDA margin stability shows consistent performance."
            }

        # Revenue Growth analysis
        revenue_growth_rows = analysis_df[analysis_df['metrics'] == 'Revenue Growth']
        if not revenue_growth_rows.empty:
            latest_growth = str(revenue_growth_rows[year_cols[-1]].iloc[0])
            prev_growth = str(revenue_growth_rows[year_cols[-2]].iloc[0]) if len(year_cols) > 1 else "N/A"
            takeaways["revenue_growth_takeaway"] = f"{company_ticker}'s revenue growth of {latest_growth} in {year_cols[-1]} shows solid momentum compared to {prev_growth} in {year_cols[-2]}."

        # Contribution/Gross Margin analysis
        margin_rows = analysis_df[analysis_df['metrics'] == 'Contribution Margin']
        if not margin_rows.empty:
            latest_margin = str(margin_rows[year_cols[-1]].iloc[0])
            prev_margin = str(margin_rows[year_cols[-2]].iloc[0]) if len(year_cols) > 1 else "N/A"
            takeaways["gross_margin_takeaway"] = f"{company_ticker}'s contribution margin improved to {latest_margin} in {year_cols[-1]} from {prev_margin} in {year_cols[-2]}, indicating operational efficiency gains."

        # SG&A Margin analysis
        sga_rows = analysis_df[analysis_df['metrics'] == 'SG&A Margin']
        if not sga_rows.empty:
            latest_sga = str(sga_rows[year_cols[-1]].iloc[0])
            prev_sga = str(sga_rows[year_cols[-2]].iloc[0]) if len(year_cols) > 1 else "N/A"
            takeaways["sga_margin_takeaway"] = f"{company_ticker}'s SG&A margin of {latest_sga} in {year_cols[-1]} compared to {prev_sga} in {year_cols[-2]} demonstrates expense management focus."

        # EBITDA Margin analysis
        ebitda_rows = analysis_df[analysis_df['metrics'] == 'EBITDA Margin']
        if not ebitda_rows.empty:
            latest_ebitda = str(ebitda_rows[year_cols[-1]].iloc[0])
            prev_ebitda = str(ebitda_rows[year_cols[-2]].iloc[0]) if len(year_cols) > 1 else "N/A"
            takeaways["ebitda_margin_takeaway"] = f"{company_ticker}'s EBITDA margin of {latest_ebitda} in {year_cols[-1]} vs {prev_ebitda} in {year_cols[-2]} shows stable profitability."

    except Exception as e:
        print(f"Warning: Error generating takeaways: {e}")
        # Return default takeaways
        takeaways = {
            "revenue_growth_takeaway": f"{company_ticker}'s revenue growth shows consistent performance trends.",
            "gross_margin_takeaway": f"{company_ticker}'s gross profit margins demonstrate operational effectiveness.",
            "sga_margin_takeaway": f"{company_ticker}'s SG&A expense management shows disciplined cost control.",
            "ebitda_margin_takeaway": f"{company_ticker}'s EBITDA margin stability reflects strong underlying fundamentals."
        }

    return takeaways


def _looks_like_csv_text(text_content: str) -> bool:
    """Detect an actual delimited table without rejecting comma-rich prose."""
    content = (text_content or "").lower().strip()
    if not content:
        return False
    first_line = content.splitlines()[0]
    if first_line.startswith(("year,", "ticker,", "date,")):
        return True
    return (
        len(first_line) < 250
        and first_line.count(",") >= 3
        and not any(
            re.search(rf"\b{word}\b", first_line)
            for word in ["the", "and", "is", "are", "has", "have"]
        )
    )


def validate_and_fix_text_content(text_content: str, text_type: str, company_name: str, company_ticker: str) -> str:
    """Validate text content and provide basic validation without fallbacks."""
    if not text_content or text_content.strip() == "":
        print(f"⚠️ Warning: {text_type} is empty")
        return ""
    
    # Check if content looks like CSV data (especially for competitor_analysis and major_takeaways)
    if text_type in ["competitor_analysis", "major_takeaways"]:
        if _looks_like_csv_text(text_content):
            print(f"⚠️ Warning: {text_type} contains CSV-like data, marking for regeneration")
            return ""  # Return empty to trigger regeneration
    
    print(f"✅ {text_type} validation passed ({len(text_content)} chars)")
    return text_content


def regenerate_text_if_needed(text_content: str, text_type: str, company_name: str, company_ticker: str, 
                             analysis_df: pd.DataFrame, peer_ebitda_df: pd.DataFrame, 
                             peer_ev_ebitda_df: pd.DataFrame, api_key: str = None) -> str:
    """Generate text content using AI, calling the single unified function."""
    
    # This function now handles all text types through the same logic if regeneration is enabled.
    if text_type in ["competitor_analysis", "major_takeaways"] and api_key:
        try:
            # Prepare data for generation
            data_for_generation = {
                "financial_metrics": analysis_df,
                "peer_ebitda": peer_ebitda_df,
                "peer_ev_ebitda": peer_ev_ebitda_df,
            }
            
            print(f"🤖 Regenerating '{text_type}' using AI...")
            # Call the single, unified text generation function
            generated_text = generate_text_section(
                data_for_generation, 
                text_type, 
                api_key, 
                company_name, 
                company_ticker
            )
            
            # Basic validation of the generated content
            if generated_text and len(generated_text.strip()) > 50:
                print(f"✅ Successfully regenerated '{text_type}' using AI")
                return generated_text
            else:
                print(f"❌ AI regenerated '{text_type}' is insufficient, using original content from file.")
                return validate_and_fix_text_content(text_content, text_type, company_name, company_ticker)
            
        except Exception as e:
            print(f"❌ Failed to regenerate '{text_type}' with AI: {e}")
            return validate_and_fix_text_content(text_content, text_type, company_name, company_ticker)
    
    # For other text types or if regeneration is off, just validate the content from the file.
    return validate_and_fix_text_content(text_content, text_type, company_name, company_ticker)


def process_text_content(args, analysis_df, peer_ebitda_df, peer_ev_ebitda_df, openai_api_key):
    """Process all text content with enhanced AI generation for competitor analysis and takeaways."""
    
    print("📖 Loading and processing text content...")
    
    # Load raw text content
    raw_texts = {
        "tagline": load_text_from_file(args.tagline_file),
        "company_overview": load_text_from_file(args.company_overview_file),
        "investment_overview": load_text_from_file(args.investment_overview_file),
        "valuation_overview": load_text_from_file(args.valuation_overview_file),
        "risks": load_text_from_file(args.risks_file),
        "competitor_analysis": load_text_from_file(args.competitor_analysis_file),
        "major_takeaways": load_text_from_file(args.major_takeaways_file),
        "news_summary": load_text_from_file(args.news_summary_file) if args.news_summary_file else ""
    }
    
    # Process text content
    processed_texts = {}
    for text_type, raw_content in raw_texts.items():
        print(f"📝 Processing {text_type}...")
        
        # Check if content looks like CSV data (for competitor_analysis and major_takeaways)
        if text_type in ["competitor_analysis", "major_takeaways"] and raw_content:
            is_csv_data = _looks_like_csv_text(raw_content)
            
            # Force regeneration for CSV-like data even without the flag
            if is_csv_data and openai_api_key:
                print(f"⚠️ Detected CSV data in {text_type}, forcing AI regeneration...")
                processed_texts[text_type] = regenerate_text_if_needed(
                    raw_content or "", text_type, args.company_name, args.company_ticker,
                    analysis_df, peer_ebitda_df, peer_ev_ebitda_df, openai_api_key
                )
            # If no API key, provide a fallback
            elif is_csv_data:
                print(f"⚠️ CSV data detected in {text_type} but no API key available, using fallback...")
                if text_type == "competitor_analysis":
                    processed_texts[text_type] = f"{args.company_name} demonstrates competitive positioning within its industry sector through consistent financial performance and strategic market positioning relative to key competitors."
                else:  # major_takeaways
                    processed_texts[text_type] = f"Revenue Growth: {args.company_name}'s revenue growth shows consistent performance trends.\n\nGross Profit Margin: {args.company_name}'s gross profit margins demonstrate operational effectiveness.\n\nSG&A Expense Margin: {args.company_name}'s SG&A expense management shows disciplined cost control.\n\nEBITDA Margin Stability: {args.company_name}'s EBITDA margin stability reflects strong underlying fundamentals."
            else:
                # Regular flow for non-CSV data
                if args.enable_text_regeneration and openai_api_key:
                    processed_texts[text_type] = regenerate_text_if_needed(
                        raw_content or "", text_type, args.company_name, args.company_ticker,
                        analysis_df, peer_ebitda_df, peer_ev_ebitda_df, openai_api_key
                    )
                else:
                    processed_texts[text_type] = validate_and_fix_text_content(
                        raw_content or "", text_type, args.company_name, args.company_ticker
                    )
        else:
            # Regular flow for other text types
            if args.enable_text_regeneration and openai_api_key:
                processed_texts[text_type] = regenerate_text_if_needed(
                    raw_content or "", text_type, args.company_name, args.company_ticker,
                    analysis_df, peer_ebitda_df, peer_ev_ebitda_df, openai_api_key
                )
            else:
                processed_texts[text_type] = validate_and_fix_text_content(
                    raw_content or "", text_type, args.company_name, args.company_ticker
                )

    print(f"✅ All text content processed")
    return processed_texts


def main():
    parser = argparse.ArgumentParser(description="Create an equity research report in HTML format with auto-fetched market data.")

    # --- Command-line arguments ---
    # Required
    parser.add_argument("--company-ticker", type=str, required=True, help="Stock ticker.")
    parser.add_argument("--company-name", type=str, required=True, help="Full company name.")
    parser.add_argument("--analysis-csv", type=str, required=True, help="Path to the financial_metrics_and_forecasts.csv file.")
    parser.add_argument("--ratios-csv", type=str, required=True, help="Path to the ratios_raw_data.csv file.")
    parser.add_argument("--tagline-file", type=str, required=True, help="Path to a text file for the report tagline.")
    parser.add_argument("--company-overview-file", type=str, required=True, help="Path to a text file for the company overview.")
    parser.add_argument("--investment-overview-file", type=str, required=True, help="Path to a text file for the investment overview.")
    parser.add_argument("--valuation-overview-file", type=str, required=True, help="Path to a text file for the valuation section.")
    parser.add_argument("--risks-file", type=str, required=True, help="Path to a text file for the risks section.")
    parser.add_argument("--competitor-analysis-file", type=str, required=True, help="Path to a text file for the competitor analysis section.")
    parser.add_argument("--major-takeaways-file", type=str, required=True, help="Path to a text file for the major takeaways section.")
    parser.add_argument("--news-summary-file", type=str, required=False, default=None, help="Path to a text file for the news summary section (optional).")

    # Optional with defaults
    parser.add_argument("--report-date", type=str, default=datetime.now(EASTERN_TZ).strftime("%B %d, %Y"), help="Date for the report (Eastern Time).")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save HTML reports. Default: ./output/[TICKER]/report/")
    parser.add_argument("--html-report-prefix", type=str, default="Equity_Report", help="Prefix for output HTML filenames.")
    parser.add_argument("--analyst-names", type=str, nargs="*", default=["Analyst Name"], help="List of analyst names.")
    parser.add_argument("--analyst-emails", type=str, nargs="*", default=["analyst@example.com"], help="List of analyst emails.")
    parser.add_argument("--research-source", type=str, default="ERA fundamental research and valuation framework", help="Source of the research.")
    parser.add_argument("--data-source-text", type=str, default="Company filings, Yahoo Finance, and ERA estimates", help="Text for data sources.")
    parser.add_argument("--disclaimer-text", type=str, default="This document is an independent research demonstration prepared by ERA for educational and informational use. It is not investment advice, an offer, or a solicitation, and no return or price target is guaranteed.", help="Disclaimer text.")
    parser.add_argument("--closing-price-date", type=str, default=datetime.now(EASTERN_TZ).strftime("%B %d, %Y"), help="Date of the share price (Eastern Time).")

    # Market data - Optional (will be auto-fetched if not provided)
    parser.add_argument("--share-price", type=float, default=None, help="Current share price (will be auto-fetched if not provided).")
    parser.add_argument("--target-price", type=float, default=None, help="12-month target price (will be auto-fetched if not provided).")
    parser.add_argument("--rating", type=str, default=None, help="Analyst rating (will be auto-fetched if not provided).")
    parser.add_argument("--market-cap", type=float, default=None, help="Market cap in billions (will be auto-fetched if not provided).")
    parser.add_argument("--volume", type=float, default=None, help="Average daily volume in millions (will be auto-fetched if not provided).")
    parser.add_argument("--fwd-pe", type=float, default=None, help="Forward P/E ratio (will be auto-fetched if not provided).")
    parser.add_argument("--pb-ratio", type=float, default=None, help="Price to Book ratio (will be auto-fetched if not provided).")
    parser.add_argument("--dividend-yield", type=str, default=None, help="Dividend yield (will be auto-fetched if not provided).")
    parser.add_argument("--free-float", type=str, default=None, help="Free float percentage (will be auto-fetched if not provided).")
    parser.add_argument("--roe", type=str, default=None, help="Return on Equity (will be auto-fetched if not provided).")
    parser.add_argument("--net-debt-to-equity", type=str, default=None, help="Net Debt to Equity ratio (will be auto-fetched if not provided).")
    parser.add_argument("--sector", type=str, default=None, help="Company sector (will be auto-fetched if not provided).")
    parser.add_argument("--industry", type=str, default=None, help="Company industry (will be auto-fetched from Yahoo Finance if not provided).")
    parser.add_argument("--week-52-range", type=str, default=None, help="52-week price range, for example '₹1,115 - ₹1,608' (auto-fetched if not provided).")

    # Configuration and paths
    parser.add_argument("--config-file", type=str, default=None, help="Path to config.ini file.")
    parser.add_argument("--logo-image-path", type=str, default="./assets/piclogo.png", help="Path to the logo image.")
    parser.add_argument("--revenue-chart-path", type=str, default=None, help="Path to a pre-generated revenue/EBITDA chart.")
    parser.add_argument("--ev-ebitda-chart-path", type=str, default=None, help="Path to a pre-generated EV/EBITDA peer comparison chart.")
    parser.add_argument("--peer-ebitda-csv", type=str, help="Path to peer_ebitda_comparison.csv.")
    parser.add_argument("--peer-ev-ebitda-csv", type=str, help="Path to peer_ev_ebitda_comparison.csv.")
    parser.add_argument("--peer-pe-csv", type=str, help="Path to peer_forward_pe_comparison.csv.")

    # Auto-fetch control
    parser.add_argument("--skip-auto-fetch", action="store_true", help="Skip automatic Yahoo/FMP market-metadata fetching.")
    
    # Text regeneration option
    parser.add_argument("--enable-text-regeneration", action="store_true", help="Enable AI text regeneration if content quality is poor.")
    
    # 新增增强功能选项
    parser.add_argument("--enable-enhanced-charts", action="store_true", help="Enable enhanced chart generation with 11 professional chart types.")
    parser.add_argument("--enable-valuation-analysis", action="store_true", help="Enable multi-method valuation analysis.")
    parser.add_argument(
        "--use-company-specific-dcf-drivers",
        action="store_true",
        help="Opt into historical company D&A, tax, NWC, sales-to-capital and capex drivers. By default ERA uses its original benchmark DCF conversion assumptions.",
    )
    parser.add_argument("--sensitivity-analysis-file", type=str, default=None, help="Path to sensitivity analysis JSON file.")
    parser.add_argument("--catalyst-analysis-file", type=str, default=None, help="Path to catalyst analysis JSON file.")
    parser.add_argument("--enhanced-news-file", type=str, default=None, help="Path to enhanced news JSON file.")
    parser.add_argument("--retail-sentiment-file", type=str, default=None, help="Path to retail sentiment JSON file.")

    args = parser.parse_args()

    # --- Setup directories ---
    output_dir = args.output_dir or os.path.join(".", "output", args.company_ticker, "report")
    os.makedirs(output_dir, exist_ok=True)
    print(f"HTML reports will be saved to: {output_dir}")

    # --- Load configuration and API key ---
    openai_api_key = None
    try:
        config = load_config(args.config_file)
        fmp_api_key = get_api_key(config, "API_KEYS", "fmp_api_key")
        if args.enable_text_regeneration:
            try:
                openai_api_key = get_api_key(config, "API_KEYS", "openai_api_key")
                print("✅ OpenAI API key loaded for text regeneration")
            except Exception as e:
                print(f"⚠️ Warning: OpenAI API key not available: {e}")
                print("Text regeneration will be disabled")
    except Exception as e:
        print(f"Warning: Could not load FMP API key: {e}")
        fmp_api_key = None

    # --- Auto-fetch market data. Yahoo metadata does not require an FMP key. ---
    auto_fetched_metrics = {}
    if not args.skip_auto_fetch:
        print(f"Auto-fetching market data for {args.company_ticker}...")
        try:
            auto_fetched_metrics = get_comprehensive_company_metrics(args.company_ticker, fmp_api_key)
            print("✅ Successfully auto-fetched market data")
            print("DEBUG Dividend Yield:", auto_fetched_metrics.get("dividend_yield"))

            # Validate market cap vs share price consistency
            try:
                _price = auto_fetched_metrics.get('share_price')
                _mktcap_b = auto_fetched_metrics.get('market_cap')
                if _price and _mktcap_b and _price > 0 and _mktcap_b > 0:
                    _implied_shares = (_mktcap_b * 1e9) / _price
                    if _implied_shares < 1e7 or _implied_shares > 1e11:
                        print(f"  ⚠️  Market cap (₹{_mktcap_b:.2f}B) may be inconsistent with share price (₹{_price:.2f})")
                    else:
                        auto_fetched_metrics.setdefault('shares_outstanding', _implied_shares)
            except Exception:
                pass
        except Exception as e:
            print(f"⚠️  Warning: Auto-fetch failed: {e}")
            print("Will use provided values or defaults")
    elif args.skip_auto_fetch:
        print("Skipping auto-fetch as requested")

    # --- Determine final values (command line args override auto-fetched) ---
    def get_value(arg_value, auto_key, default_value, format_func=None):
        """Get the final value, prioritizing: command line arg > auto-fetched > default"""
        if arg_value is not None:
            return format_func(arg_value) if format_func else arg_value
        elif auto_key in auto_fetched_metrics and auto_fetched_metrics[auto_key] is not None:
            value = auto_fetched_metrics[auto_key]
            return format_func(value) if format_func else value
        else:
            return default_value

    # Apply the logic for each metric
    share_price = get_value(args.share_price, 'share_price', 0.0, format_inr_price)
    target_price = get_value(args.target_price, 'target_price', 0.0, format_inr_price)
    rating = normalize_rating(get_value(args.rating, 'rating', "-"))
    market_cap = get_value(args.market_cap, 'market_cap', 0.0, lambda x: format_inr_amount(float(x) * 1e9 if float(x) < 1e6 else x))
    volume = get_value(args.volume, 'volume', 0.0, lambda x: f"{float(x):,.2f} mn")
    fwd_pe = get_value(args.fwd_pe, 'fwd_pe', 0.0, lambda x: f"{float(x):.1f}x")
    pb_ratio = get_value(args.pb_ratio, 'pb_ratio', 0.0, lambda x: f"{float(x):.2f}x")
    dividend_yield = get_value(
        args.dividend_yield,
        'dividend_yield',
        "-",
        lambda value: format_percent_value(value, decimals=2),
    )
    free_float = get_value(args.free_float, 'free_float', "-", format_percent_value)
    roe = get_value(args.roe, 'roe', "-", format_percent_value)
    net_debt_to_equity = get_value(args.net_debt_to_equity, 'net_debt_to_equity', "-", lambda x: f"{float(x):.2f}x" if isinstance(x, (int, float)) else clean_display_value(x))
    sector = clean_display_value(get_value(args.sector, 'sector', "Industrials"))
    industry = clean_display_value(get_value(args.industry, 'industry', 'Unknown Industry'))
    week_52_range = clean_display_value(get_value(args.week_52_range, '52w_range', '-'))

    # Print summary of what was auto-fetched vs. provided
    print(f"\n📊 Market Data Summary for {args.company_ticker}:")
    print(f"  Share Price: {share_price} {'(auto-fetched)' if args.share_price is None and 'share_price' in auto_fetched_metrics else '(provided)'}")
    print(f"  Target Price: {target_price} {'(auto-fetched)' if args.target_price is None and 'target_price' in auto_fetched_metrics else '(provided)'}")
    print(f"  Rating: {rating} {'(auto-fetched)' if args.rating is None and 'rating' in auto_fetched_metrics else '(provided)'}")
    print(f"  Market Cap: {market_cap} {'(auto-fetched)' if args.market_cap is None and 'market_cap' in auto_fetched_metrics else '(provided)'}")
    print(f"  Sector: {sector} {'(auto-fetched)' if args.sector is None and 'sector' in auto_fetched_metrics else '(provided)'}")
    print(f"  Industry: {industry} {'(auto-fetched)' if args.industry is None and auto_fetched_metrics.get('industry') else '(provided)' if args.industry is not None else '(default)'}")
    print(f"  52-Week Range: {week_52_range} {'(auto-fetched)' if args.week_52_range is None and auto_fetched_metrics.get('52w_range') else '(provided)' if args.week_52_range is not None else '(default)'}")

    # --- Load data ---
    analysis_df = load_analysis_csv(args.analysis_csv)
    if analysis_df is None:
        print("Error: Could not load analysis CSV file")
        return

    # Historical PE Ratio in the model table is trailing. Legacy forecast files
    # may also contain mechanically declining P/E values with no forecast-price
    # basis. Suppress those unsupported estimates before they reach charts,
    # narratives, or report tables; current forward P/E comes from market data.
    if "metrics" in analysis_df.columns:
        pe_mask = analysis_df["metrics"].astype(str).str.strip().eq("PE Ratio")
        forecast_columns = [column for column in analysis_df.columns if str(column).endswith("E")]
        if pe_mask.any() and forecast_columns:
            had_forecast_pe = analysis_df.loc[pe_mask, forecast_columns].notna().any(axis=None)
            analysis_df.loc[pe_mask, forecast_columns] = None
            if had_forecast_pe:
                print("⚠️ Removed unsupported forecast P/E values; current forward P/E will be used for display")

    peer_ebitda_df = load_analysis_csv(args.peer_ebitda_csv) if args.peer_ebitda_csv else pd.DataFrame()
    peer_ev_ebitda_df = load_analysis_csv(args.peer_ev_ebitda_csv) if args.peer_ev_ebitda_csv else pd.DataFrame()
    peer_pe_path = args.peer_pe_csv or os.path.join(
        os.path.dirname(args.analysis_csv), "peer_forward_pe_comparison.csv"
    )
    peer_pe_df = pd.DataFrame()
    peer_pe_diagnostics = pd.DataFrame()
    if os.path.exists(peer_pe_path):
        diagnostics_path = os.path.splitext(peer_pe_path)[0] + "_diagnostics.csv"
        if os.path.exists(diagnostics_path):
            raw_peer_pe_df = load_analysis_csv(peer_pe_path)
            peer_pe_diagnostics = load_analysis_csv(diagnostics_path)
            if (
                raw_peer_pe_df is not None
                and peer_pe_diagnostics is not None
                and not peer_pe_diagnostics.empty
                and {"ticker", "status"}.issubset(peer_pe_diagnostics.columns)
            ):
                accepted_tickers = set(
                    peer_pe_diagnostics.loc[
                        peer_pe_diagnostics["status"].astype(str).str.upper().eq("PASS"),
                        "ticker",
                    ].astype(str)
                )
                keep_columns = [
                    column for column in raw_peer_pe_df.columns
                    if str(column).lower() == "year" or str(column) in accepted_tickers
                ]
                peer_pe_df = raw_peer_pe_df[keep_columns].copy()
        else:
            print(
                "⚠️ Ignoring unaudited peer forward P/E CSV: reconciliation diagnostics are missing"
            )

    # Process text content with AI enhancement
    processed_texts = process_text_content(args, analysis_df, peer_ebitda_df, peer_ev_ebitda_df, openai_api_key)
    
    # Fix stale dates in cached text (e.g. "June 2024" → actual report date)
    import re as _re
    _report_date_label = args.report_date  # e.g. "March 2026"
    _stale_date_pattern = _re.compile(
        r'(January|February|March|April|May|June|July|August|September|October|November|December)\s+20\d{2}')
    def _fix_stale_dates(text: str) -> str:
        """Replace old month-year dates in title lines with current report date."""
        if not text:
            return text
        lines = text.split('\n')
        # Only fix the first 3 lines (titles/headers)
        for i in range(min(3, len(lines))):
            if _stale_date_pattern.search(lines[i]):
                lines[i] = _stale_date_pattern.sub(_report_date_label, lines[i])
        return '\n'.join(lines)

    # Assign processed texts
    tagline_text = processed_texts["tagline"]
    company_overview_text = _fix_stale_dates(processed_texts["company_overview"])
    investment_overview_text = _fix_stale_dates(processed_texts["investment_overview"])
    valuation_overview_text = _fix_stale_dates(processed_texts["valuation_overview"])
    risks_text = processed_texts["risks"]
    competitor_analysis_text = processed_texts["competitor_analysis"]
    major_takeaways_text = processed_texts["major_takeaways"]
    news_summary_text = processed_texts["news_summary"]  # NEW

    # --- Compute technical indicators ---
    technical_indicators = {}
   # if fmp_api_key:
     #   try:
           # technical_indicators = get_technical_indicators(args.company_ticker, fmp_api_key)
      #  except Exception as e:
       #     print(f"⚠️ Could not compute technical indicators: {e}")

    # --- Prepare report data ---
    report_data = {
        "company_ticker": args.company_ticker,
        "company_name_full": args.company_name,
        "company_name_ticker": f"{args.company_name} ({args.company_ticker})",
        "report_date": args.report_date,
        "sector": sector,
        "industry": industry,
        "share_price": share_price,
        "target_price": target_price,
        "rating": rating,
        "market_cap": market_cap,
        "volume": volume,
        "fwd_pe": fwd_pe,
        "pb_ratio": pb_ratio,
        "roe": roe,
        "free_float": free_float,
        "dividend_yield": dividend_yield,
        "net_debt_to_equity": net_debt_to_equity,
        "52w_range": week_52_range,
        "tagline": tagline_text,
        "company_overview": company_overview_text,
        "investment_overview": investment_overview_text,
        "valuation_overview": valuation_overview_text,
        "risks": risks_text,
        "competitor_analysis": competitor_analysis_text,
        "major_takeaways": major_takeaways_text,
        "news_summary": news_summary_text,  # NEW
        "research_source": args.research_source,
        "data_source_text": args.data_source_text,
        "disclaimer_text": args.disclaimer_text,
        "logo_image_path": args.logo_image_path,
        "analyst_names": args.analyst_names,
        "analyst_emails": args.analyst_emails,
        "closing_price_date": args.closing_price_date,
        "technical_indicators": technical_indicators,
        "retail_sentiment": {},
    }

    # --- Generate or load charts ---
    print("Handling charts...")
    if args.revenue_chart_path and os.path.exists(args.revenue_chart_path):
        report_data['revenue_chart_path'] = args.revenue_chart_path
    else:
        chart_path = os.path.join(output_dir, f"{args.company_ticker}_revenue_ebitda_chart.png")
        chart_result = generate_revenue_ebitda_chart(analysis_df, chart_path, args.company_ticker)
        report_data['revenue_chart_path'] = chart_result or ""

    # Generate EPS × PE chart
    eps_pe_chart_path = os.path.join(output_dir, f"{args.company_ticker}_eps_pe_chart.png")
    eps_pe_chart_result = generate_eps_pe_chart(analysis_df, eps_pe_chart_path, args.company_ticker)
    report_data['eps_pe_chart_path'] = eps_pe_chart_result or ""

    if args.ev_ebitda_chart_path and os.path.exists(args.ev_ebitda_chart_path):
        report_data['ev_ebitda_chart_path'] = args.ev_ebitda_chart_path
    elif peer_ev_ebitda_df is not None and not peer_ev_ebitda_df.empty:
        if 'year' in peer_ev_ebitda_df.columns:
            peer_ev_ebitda_df.set_index('year', inplace=True)
        chart_path = os.path.join(output_dir, f"{args.company_ticker}_peer_ev_ebitda_chart.png")
        chart_result = generate_ev_ebitda_peer_chart(peer_ev_ebitda_df, chart_path, args.company_ticker)
        report_data['ev_ebitda_chart_path'] = chart_result or ""
    else:
        report_data['ev_ebitda_chart_path'] = ""

    # --- Enhanced Charts Generation ---
    if args.enable_enhanced_charts:
        print("Generating enhanced charts...")
        try:
            chart_config = ChartConfig()
            enhanced_chart_gen = EnhancedChartGenerator(chart_config)
            enhanced_charts = {}
            
            # Prepare financial data dict for generate_all_charts
            # Load income statement data if available
            income_csv_path = os.path.join(os.path.dirname(args.analysis_csv), "income_statement_raw_data.csv")
            income_df = pd.DataFrame()
            if os.path.exists(income_csv_path):
                income_df = pd.read_csv(income_csv_path)
                print(f"✅ Loaded income statement data from {income_csv_path}")
            
            # Load price data if available
            price_csv_path = os.path.join(os.path.dirname(args.analysis_csv), "historical_price_full.csv")
            price_df = pd.DataFrame()
            if os.path.exists(price_csv_path):
                price_df = pd.read_csv(price_csv_path)
                print(f"✅ Loaded price data from {price_csv_path}")
            
            financial_data_for_charts = {
                'analysis': analysis_df,
                'income_statement': income_df,
                'peer_data': {},
                'valuation_data': {}
            }
            
            # Generate EPS × PE chart (works with analysis_df)
            eps_pe_result = enhanced_chart_gen.generate_eps_pe_chart(
                analysis_df, args.company_ticker, output_dir
            )
            if eps_pe_result:
                enhanced_charts['eps_pe'] = eps_pe_result
                print(f"✅ Generated EPS × PE chart")
            
            # Generate charts that work with income_df if available
            if not income_df.empty:
                # Revenue YoY chart
                revenue_yoy_result = enhanced_chart_gen.generate_revenue_yoy_chart(
                    income_df, args.company_ticker, output_dir
                )
                if revenue_yoy_result:
                    enhanced_charts['revenue_yoy'] = revenue_yoy_result
                    print(f"✅ Generated Revenue YoY chart")
                
                # EBITDA Margin chart
                ebitda_margin_result = enhanced_chart_gen.generate_ebitda_margin_chart(
                    income_df, args.company_ticker, output_dir
                )
                if ebitda_margin_result:
                    enhanced_charts['ebitda_margin'] = ebitda_margin_result
                    print(f"✅ Generated EBITDA Margin chart")
            
            # ========== 高级图表生成 ==========
            print("Generating advanced charts...")
            
            # 1. 股价走势图（含移动平均线和成交量）
          #  if not price_df.empty:
           #     stock_price_path = os.path.join(output_dir, f"{args.company_ticker}_stock_price_chart.png")
            #    stock_price_result = generate_stock_price_chart(
             #       price_df, stock_price_path, args.company_ticker, "1Y"
              #  )
               # if stock_price_result:
                #    enhanced_charts['stock_price'] = stock_price_result
                 #   print(f"✅ Generated Stock Price chart")
                
                # 2. 技术指标图（RSI, MACD）
                #tech_indicators_path = os.path.join(output_dir, f"{args.company_ticker}_technical_indicators.png")
                # tech_result = generate_technical_indicators_chart(
                 #   price_df, tech_indicators_path, args.company_ticker
               # )
                #if tech_result:
                 #   enhanced_charts['technical_indicators'] = tech_result
                  #  print(f"✅ Generated Technical Indicators chart")
            #
            # 3. 财务比率雷达图
            financial_ratios = {}
            if analysis_df is not None and not analysis_df.empty:
                # 从分析数据中提取财务比率
                ratio_metrics = ['EBITDA Margin', 'Contribution Margin', 'SG&A Margin', 'Revenue Growth']
                year_cols = [col for col in analysis_df.columns if col.endswith('A')]
                if year_cols:
                    latest_year = sorted(year_cols)[-1]
                    for metric in ratio_metrics:
                        row = analysis_df[analysis_df['metrics'] == metric]
                        if not row.empty:
                            val = row[latest_year].iloc[0]
                            if isinstance(val, str):
                                val = val.replace('%', '')
                            try:
                                financial_ratios[metric] = float(val)
                            except:
                                pass
                
                # 添加其他比率
                if roe and roe != 'N/A':
                    try:
                        financial_ratios['ROE'] = float(str(roe).replace('%', ''))
                    except:
                        pass
                if fwd_pe and fwd_pe != 'N/A':
                    try:
                        financial_ratios['P/E Ratio'] = float(str(fwd_pe).replace('x', ''))
                    except:
                        pass
            
            if financial_ratios:
                radar_path = os.path.join(output_dir, f"{args.company_ticker}_financial_radar.png")
                radar_result = generate_financial_radar_chart(
                    financial_ratios, radar_path, args.company_ticker
                )
                if radar_result:
                    enhanced_charts['financial_radar'] = radar_result
                    print(f"✅ Generated Financial Radar chart")
            
            # 4. 敏感性热力图（如果有敏感性分析数据）
            if report_data.get('sensitivity_analysis'):
                sensitivity_data = report_data['sensitivity_analysis']
                if 'matrix' in sensitivity_data:
                    sensitivity_df = pd.DataFrame(sensitivity_data['matrix'])
                    heatmap_path = os.path.join(output_dir, f"{args.company_ticker}_sensitivity_heatmap.png")
                    heatmap_result = generate_sensitivity_heatmap(
                        sensitivity_df, heatmap_path, args.company_ticker
                    )
                    if heatmap_result:
                        enhanced_charts['sensitivity_heatmap'] = heatmap_result
                        print(f"✅ Generated Sensitivity Heatmap")
            
            # 5. 估值瀑布图（如果有估值分析数据）
            if report_data.get('valuation_analysis'):
                valuation_data = report_data['valuation_analysis']
                # 构建瀑布图数据
                waterfall_data = {}
                if 'ev_ebitda' in valuation_data:
                    waterfall_data['EV/EBITDA'] = valuation_data['ev_ebitda'].get('target_price', 0)
                if 'dcf' in valuation_data:
                    waterfall_data['DCF'] = valuation_data['dcf'].get('target_price', 0)
                if 'peer_comparison' in valuation_data:
                    waterfall_data['Peer Comp'] = valuation_data['peer_comparison'].get('target_price', 0)
                
                if waterfall_data:
                    waterfall_path = os.path.join(output_dir, f"{args.company_ticker}_valuation_waterfall.png")
                    waterfall_result = generate_valuation_waterfall_chart(
                        waterfall_data, waterfall_path, args.company_ticker
                    )
                    if waterfall_result:
                        enhanced_charts['valuation_waterfall'] = waterfall_result
                        print(f"✅ Generated Valuation Waterfall chart")
            
            # 6. 现金流分析图（如果有现金流数据）
            cashflow_csv_path = os.path.join(os.path.dirname(args.analysis_csv), "cash_flow_statement_raw_data.csv")
            if os.path.exists(cashflow_csv_path):
                try:
                    cashflow_df = pd.read_csv(cashflow_csv_path)
                    if not cashflow_df.empty:
                        # 提取现金流数据
                        cf_data = {
                            'periods': cashflow_df['calendarYear'].tolist() if 'calendarYear' in cashflow_df.columns else [],
                            'Operating': cashflow_df['operatingCashFlow'].tolist() if 'operatingCashFlow' in cashflow_df.columns else [],
                            'Investing': cashflow_df['netCashUsedForInvestingActivites'].tolist() if 'netCashUsedForInvestingActivites' in cashflow_df.columns else [],
                            'Financing': cashflow_df['netCashUsedProvidedByFinancingActivities'].tolist() if 'netCashUsedProvidedByFinancingActivities' in cashflow_df.columns else []
                        }
                        
                        if cf_data['Operating']:
                            cashflow_path = os.path.join(output_dir, f"{args.company_ticker}_cash_flow_chart.png")
                            cf_result = generate_cash_flow_chart(
                                cf_data, cashflow_path, args.company_ticker
                            )
                            if cf_result:
                                enhanced_charts['cash_flow'] = cf_result
                                print(f"✅ Generated Cash Flow chart")
                except Exception as e:
                    print(f"⚠️ Error generating cash flow chart: {e}")
            
            report_data['enhanced_charts'] = enhanced_charts
            print(f"✅ Generated {len(enhanced_charts)} enhanced charts total")
        except Exception as e:
            print(f"⚠️ Error generating enhanced charts: {e}")
            import traceback
            traceback.print_exc()
            report_data['enhanced_charts'] = {}

    # --- Valuation Analysis ---
    if args.enable_valuation_analysis:
        print("Performing valuation analysis...")
        try:
            # Prepare financial data for valuation engine
            analysis_directory = os.path.dirname(args.analysis_csv)
            balance_sheet_path = os.path.join(analysis_directory, "balance_sheet_raw_data.csv")
            income_statement_path = os.path.join(analysis_directory, "income_statement_raw_data.csv")
            cash_flow_path = os.path.join(analysis_directory, "cash_flow_statement_raw_data.csv")
            if not os.path.exists(cash_flow_path):
                cash_flow_path = os.path.join(analysis_directory, "cash_flow_raw_data.csv")
            key_metrics_path = os.path.join(analysis_directory, "key_metrics_raw_data.csv")

            def load_optional_valuation_csv(path):
                try:
                    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
                except Exception as exc:
                    print(f"⚠️ Could not load valuation input {path}: {exc}")
                    return pd.DataFrame()

            income_statement_df = load_optional_valuation_csv(income_statement_path)
            balance_sheet_df = load_optional_valuation_csv(balance_sheet_path)
            cash_flow_df = load_optional_valuation_csv(cash_flow_path)
            key_metrics_df = load_optional_valuation_csv(key_metrics_path)
            net_debt = None
            total_debt = None
            cash_and_equivalents = None
            statement_shares = None

            try:
                if not balance_sheet_df.empty:
                    bs_df = balance_sheet_df.sort_values("year", ascending=False) if "year" in balance_sheet_df.columns else balance_sheet_df
                    if "Net Debt" in bs_df.columns and not bs_df["Net Debt"].dropna().empty:
                        net_debt = bs_df["Net Debt"].dropna().iloc[0]
                    if "Total Debt" in bs_df.columns and not bs_df["Total Debt"].dropna().empty:
                        total_debt = bs_df["Total Debt"].dropna().iloc[0]
                    for cash_column in [
                        "Cash Cash Equivalents And Short Term Investments",
                        "Cash And Cash Equivalents",
                        "Cash Financial",
                    ]:
                        if cash_column in bs_df.columns and not bs_df[cash_column].dropna().empty:
                            cash_and_equivalents = bs_df[cash_column].dropna().iloc[0]
                            break
                    for shares_column in ["Ordinary Shares Number", "Share Issued"]:
                        if shares_column in bs_df.columns and not bs_df[shares_column].dropna().empty:
                            statement_shares = bs_df[shares_column].dropna().iloc[0]
                            break
            except Exception as e:
                print(f"⚠️ Could not load net debt from balance sheet: {e}")

            shares_outstanding = auto_fetched_metrics.get('shares_outstanding') or statement_shares or 1e9
            market_cap_value = auto_fetched_metrics.get('market_cap')
            if market_cap_value is not None and market_cap_value < 1e6:
                market_cap_value = market_cap_value * 1e9

            financial_data_for_valuation = {
                'analysis': analysis_df,
                'key_metrics': key_metrics_df,
                # The same audited statement snapshots feed both operating
                # drivers and WACC; generic fallbacks are used only when an
                # individual historical ratio cannot be derived.
                'income_statement': income_statement_df,
                'balance_sheet': balance_sheet_df,
                'cash_flow': cash_flow_df,
                'wacc_income_statement': income_statement_df,
                'wacc_balance_sheet': balance_sheet_df,
                'company_ticker': args.company_ticker,
                'company_name': args.company_name,
                'sector': sector,
                'industry': industry,
                'business_summary': processed_texts.get('company_overview', ''),
                'current_price': float(share_price.replace('₹', '').replace('$', '').replace(',', '')) if isinstance(share_price, str) else share_price,
                'shares_outstanding': shares_outstanding,
                'forward_eps': auto_fetched_metrics.get('forward_eps'),
                'trailing_eps': auto_fetched_metrics.get('trailing_eps'),
                'trailing_pe': auto_fetched_metrics.get('trailing_pe'),
                'market_cap': market_cap_value,
                'total_debt': total_debt,
                'cash_and_equivalents': cash_and_equivalents,
                'net_debt': net_debt,
                'beta': auto_fetched_metrics.get('beta'),
                'benchmark_ticker': '^NSEI',
                # Yahoo Finance enterpriseToEbitda is a current/trailing
                # observation, so pair it with latest actual EBITDA.
                'ev_ebitda_multiple_basis': 'trailing',
                'ev_ebitda_multiple_basis_source': 'Yahoo Finance current enterpriseToEbitda peer observations',
            }

            # Prepare peer data if available
            peer_data_for_valuation = {}

            # Pass peer EBITDA history so the valuation engine can calculate
            # growth-adjusted peer multiples dynamically.
            if peer_ebitda_df is not None and not peer_ebitda_df.empty:
                peer_data_for_valuation["peer_ebitda_df"] = peer_ebitda_df.copy()

            if peer_ev_ebitda_df is not None and not peer_ev_ebitda_df.empty:
                try:
                    latest = peer_ev_ebitda_df.iloc[-1]
                    for ticker, multiple in latest.items():
                        if pd.notna(multiple):
                            peer_record = peer_data_for_valuation.setdefault(ticker, {})
                            peer_record["ev_ebitda"] = float(multiple)
                            peer_record["ev_ebitda_basis"] = "trailing"
                            if not peer_pe_diagnostics.empty and "ticker" in peer_pe_diagnostics.columns:
                                diagnostic_row = peer_pe_diagnostics[
                                    peer_pe_diagnostics["ticker"].astype(str).eq(str(ticker))
                                ]
                                if not diagnostic_row.empty:
                                    peer_record["sector"] = diagnostic_row.iloc[-1].get("sector")
                                    peer_record["industry"] = diagnostic_row.iloc[-1].get("industry")
                    print("Peer data for valuation:")
                    print({k: v for k, v in peer_data_for_valuation.items() if k != "peer_ebitda_df"})
                except Exception as e:
                    print(f"⚠️ Error preparing peer data for valuation: {e}")
                    peer_data_for_valuation = {}

            if peer_pe_df is not None and not peer_pe_df.empty:
                try:
                    latest_pe = peer_pe_df.iloc[-1]
                    for ticker, multiple in latest_pe.items():
                        if str(ticker).lower() != "year" and pd.notna(multiple):
                            peer_record = peer_data_for_valuation.setdefault(ticker, {})
                            peer_record["forward_pe"] = float(multiple)
                            if not peer_pe_diagnostics.empty and "ticker" in peer_pe_diagnostics.columns:
                                diagnostic_row = peer_pe_diagnostics[
                                    peer_pe_diagnostics["ticker"].astype(str).eq(str(ticker))
                                ]
                                if not diagnostic_row.empty:
                                    peer_record["sector"] = diagnostic_row.iloc[-1].get("sector")
                                    peer_record["industry"] = diagnostic_row.iloc[-1].get("industry")
                    peer_data_for_valuation["peer_pe_df"] = peer_pe_df.copy()
                except Exception as e:
                    print(f"⚠️ Error preparing peer P/E data for valuation: {e}")

            # Run the three active methods only: EV/EBITDA, forward P/E, and DCF.
            # Instantiate valuation engine with prepared data
            try:
                valuation_engine = ValuationEngine(financial_data_for_valuation, peer_data_for_valuation)
            except Exception as e:
                print(f"⚠️ Error initializing ValuationEngine: {e}")
                raise

            applicability = valuation_engine.assess_valuation_applicability()
            if applicability['standard_valuation_applicable']:
                decisions = applicability.get("methods", {})
                if decisions.get("EV/EBITDA", {}).get("eligible"):
                    valuation_engine.calculate_ev_ebitda_valuation()
                else:
                    valuation_engine.add_method_exclusion("EV/EBITDA", decisions.get("EV/EBITDA", {}))
                if decisions.get("P/E", {}).get("eligible"):
                    valuation_engine.calculate_pe_valuation()
                else:
                    valuation_engine.add_method_exclusion("P/E", decisions.get("P/E", {}))
                if decisions.get("DCF", {}).get("eligible"):
                    valuation_engine.calculate_dcf_valuation({
                        "use_original_era_dcf": not args.use_company_specific_dcf_drivers,
                    })
                else:
                    valuation_engine.add_method_exclusion("DCF", decisions.get("DCF", {}))
            else:
                valuation_engine.add_applicability_notice(applicability)
                print(f"⚠️ Standard valuation methods skipped: {applicability['reason']}")
                print(f"   Recommended: {applicability['recommended_method']}")

            # Synthesize weighted average
            synthesis = valuation_engine.synthesize_valuation()

            # Build structured results for HTML rendering
            valuation_results = {
                'synthesis': synthesis,
                'methods': []
            }
            for r in valuation_engine.valuation_results:
                if r.target_price > 0 or not r.eligible_for_synthesis:
                    valuation_results['methods'].append({
                        'method': r.method,
                        'target_price': r.target_price,
                        'low_estimate': r.low_estimate,
                        'high_estimate': r.high_estimate,
                        'assumptions': r.assumptions,
                        'confidence': r.confidence,
                        'description': r.description,
                        'eligible_for_synthesis': r.eligible_for_synthesis,
                        'method_fit_score': r.method_fit_score,
                        'exclusion_reason': r.exclusion_reason,
                        'weight_reason': r.weight_reason,
                        'weight_factors': r.weight_factors,
                    })

            valuation_audit_path = os.path.join(output_dir, "valuation_audit.json")
            with open(valuation_audit_path, "w", encoding="utf-8") as audit_file:
                json.dump(
                    valuation_results,
                    audit_file,
                    indent=2,
                    ensure_ascii=False,
                    default=lambda value: (
                        value.item() if hasattr(value, "item") else str(value)
                    ),
                )
            print(f"✅ Saved valuation audit trail: {valuation_audit_path}")

            report_data['valuation_analysis'] = valuation_results
            eligible_method_count = sum(
                1 for method in valuation_results['methods']
                if method.get('eligible_for_synthesis', True) and method.get('target_price', 0) > 0
            )
            excluded_method_count = len(valuation_results['methods']) - eligible_method_count
            print(
                f"✅ Valuation analysis completed with {eligible_method_count} eligible method(s) "
                f"and {excluded_method_count} disclosed exclusion(s)"
            )
            if synthesis.get('target_price') and synthesis['target_price'] > 0:
                report_data["target_price"] = format_inr_price(synthesis['target_price'])
                report_data["valuation_synthesis"] = synthesis
                # Valuation is calculated after the initial AI text sections.
                # Replace any pre-valuation placeholder with a deterministic
                # narrative tied directly to the completed method outputs.
                method_weights = {
                    item.get('method'): item.get('normalized_weight')
                    for item in synthesis.get('individual_results', [])
                    if item.get('method')
                }
                method_sentences = []
                limitation_notes = []
                for method in valuation_results['methods']:
                    method_name = method.get('method', 'Valuation method')
                    if method_name == 'Peer Comparison':
                        continue
                    assumptions = method.get('assumptions', {}) or {}
                    if not method.get('eligible_for_synthesis', True) or method.get('target_price', 0) <= 0:
                        reasons = assumptions.get('Exclusion Reasons') or [method.get('exclusion_reason')]
                        if not isinstance(reasons, (list, tuple)):
                            reasons = [reasons]
                        limitation_notes.extend(
                            str(reason).rstrip('.') + '.' for reason in reasons if reason
                        )
                        continue
                    weight = method_weights.get(method_name)
                    weight_text = f", carrying a {weight * 100:.1f}% synthesis weight" if weight is not None else ""
                    method_sentences.append(
                        f"{method_name} indicates {format_inr_price(method.get('target_price', 0))} per share "
                        f"within a {format_inr_price(method.get('low_estimate', 0))} to "
                        f"{format_inr_price(method.get('high_estimate', 0))} range{weight_text}."
                    )
                    warnings = assumptions.get('Validation Warnings', [])
                    if isinstance(warnings, str):
                        warnings = [warnings]
                    for warning in warnings or []:
                        if warning and str(warning).lower() != 'none':
                            limitation_notes.append(str(warning).rstrip('.') + '.')

                current_price_value = synthesis.get('current_price', 0)
                upside = synthesis.get('upside', 0)
                direction = "upside" if upside >= 0 else "downside"
                valuation_paragraphs = [
                    "ERA's valuation conclusion is based on the completed valuation engine rather than an external analyst target. "
                    + " ".join(method_sentences),
                    f"The confidence-weighted target price is {format_inr_price(synthesis['target_price'])}, compared with "
                    f"a current price of {format_inr_price(current_price_value)}, implying {abs(upside):.1f}% {direction}. "
                    f"The combined scenario range is {format_inr_price(synthesis['range'][0])} to "
                    f"{format_inr_price(synthesis['range'][1])}.",
                ]
                if limitation_notes:
                    valuation_paragraphs.append(
                        "Interpretation should remain directional: " + " ".join(dict.fromkeys(limitation_notes))
                    )
                report_data['valuation_overview'] = "\n\n".join(valuation_paragraphs)
                report_data['tagline'] = build_post_valuation_investment_thesis(
                    report_data.get('tagline', ''),
                    args.company_name,
                    analysis_df,
                    synthesis,
                )
                print("  Investment thesis synchronized with forecast and valuation outputs")
                print(f"  Synthesized target: {format_inr_price(synthesis['target_price'])} "
                      f"(range {format_inr_price(synthesis['range'][0])}-{format_inr_price(synthesis['range'][1])}, "
                      f"upside {synthesis['upside']:.1f}%)")
        except Exception as e:
            print(f"⚠️ Error performing valuation analysis: {e}")
            import traceback
            traceback.print_exc()
            report_data['valuation_analysis'] = {}

    # --- Load Enhanced Analysis Files ---
    # ``json`` is imported at module level. Keeping a second import inside
    # ``main`` makes it a local name and breaks the earlier valuation audit dump.
    
    # Load sensitivity analysis
    if args.sensitivity_analysis_file and os.path.exists(args.sensitivity_analysis_file):
        print(f"Loading sensitivity analysis from {args.sensitivity_analysis_file}...")
        try:
            with open(args.sensitivity_analysis_file, 'r', encoding='utf-8') as f:
                report_data['sensitivity_analysis'] = json.load(f)
            print("✅ Sensitivity analysis loaded")
        except Exception as e:
            print(f"⚠️ Error loading sensitivity analysis: {e}")
            report_data['sensitivity_analysis'] = {}
    
    # Load catalyst analysis
    if args.catalyst_analysis_file and os.path.exists(args.catalyst_analysis_file):
        print(f"Loading catalyst analysis from {args.catalyst_analysis_file}...")
        try:
            with open(args.catalyst_analysis_file, 'r', encoding='utf-8') as f:
                catalyst_data = json.load(f)
            # Re-classify sentiments for cached data (fix analyst action misclassification)
            _pos_patterns = ['acquires new holdings', 'initiates coverage', 'initiate coverage',
                             'starts coverage', 'begins coverage', 'upgrades to', 'builds position',
                             'overweight', 'buy rating', 'outperform', 'top pick', 'new position']
            def _fix_sentiment(desc):
                dl = desc.lower()
                for p in _pos_patterns:
                    if p in dl:
                        return 'positive'
                return None
            # Fix catalysts list
            if 'catalysts' in catalyst_data:
                for cat in catalyst_data['catalysts']:
                    fix = _fix_sentiment(cat.get('description', ''))
                    if fix:
                        cat['sentiment'] = fix
            # Fix categorized lists
            if 'categorized' in catalyst_data:
                moved = []
                for cat_item in catalyst_data['categorized'].get('negative', []):
                    fix = _fix_sentiment(cat_item.get('description', ''))
                    if fix:
                        cat_item['sentiment'] = fix
                        moved.append(cat_item)
                for m in moved:
                    catalyst_data['categorized']['negative'].remove(m)
                    catalyst_data['categorized'].setdefault('positive', []).append(m)
            # Fix top_catalysts
            if 'top_catalysts' in catalyst_data:
                for tc in catalyst_data['top_catalysts']:
                    fix = _fix_sentiment(tc.get('catalyst', ''))
                    if fix:
                        tc['sentiment'] = fix
                        tc['weighted_impact'] = abs(tc.get('weighted_impact', 0))
            report_data['catalyst_analysis'] = catalyst_data
            print("✅ Catalyst analysis loaded (sentiments re-validated)")
        except Exception as e:
            print(f"⚠️ Error loading catalyst analysis: {e}")
            report_data['catalyst_analysis'] = {}
    
    # Disable enhanced news for cleaner interview-ready report
    report_data['enhanced_news'] = {}

    # Disable retail sentiment for cleaner interview-ready report
    retail_sentiment_path = None

    if retail_sentiment_path and os.path.exists(retail_sentiment_path):
        print(f"Loading retail sentiment insights from {retail_sentiment_path}...")
        try:
            with open(retail_sentiment_path, "r", encoding="utf-8") as f:
                report_data["retail_sentiment"] = json.load(f)
            print("✅ Retail sentiment insights loaded")
        except Exception as e:
            print(f"⚠️ Error loading retail sentiment insights: {e}")
            report_data["retail_sentiment"] = {}

    # --- Format tables for HTML (EXCLUDE ESTIMATES FOR PAGE 3 TABLES) ---
    print("Formatting tables for HTML...")

    # For Page 3 tables, filter to only include actual years (no estimates)
    analysis_actual_only = filter_actual_years_only(analysis_df)
    analysis_actual_display = analysis_actual_only.copy()
    if not analysis_actual_display.empty:
        for col in analysis_actual_display.columns:
            if col != "metrics":
                analysis_actual_display[col] = analysis_actual_display[col].apply(format_report_cell)

    summary_metrics = [
        "Revenue",
        "Revenue Growth",
        "Contribution Profit",
        "Contribution Margin",
        "EBITDA",
        "EBITDA Margin",
        "SG&A",
        "SG&A Margin",
    ]
    financial_summary_df = analysis_actual_display[analysis_actual_display["metrics"].isin(summary_metrics)].set_index("metrics")
    financial_summary_df = financial_summary_df.reindex([m for m in summary_metrics if m in financial_summary_df.index])

    # Remove fully blank actual-year columns such as 2022A when the source has no values.
    blank_cols = []
    for col in financial_summary_df.columns:
        values = financial_summary_df[col].astype(str).str.strip().str.lower()
        if values.isin(["-", "nan", "none", "n/a", "na", ""]).all():
            blank_cols.append(col)
    if blank_cols:
        financial_summary_df = financial_summary_df.drop(columns=blank_cols)

    report_data["financial_summary_table_html"] = format_dataframe_to_html_table(financial_summary_df, table_id="financial-summary")

    # Add a broker-style forecast summary and condensed historical statements.
    # Raw accounting statements are read from the same analysis directory, so
    # this adds no new API dependency and does not invent unsupported forecasts.
    report_data.update(build_public_financial_tables(args.analysis_csv, analysis_df))

    valuation_metrics = ["Revenue Growth", "Contribution Margin", "EBITDA Margin", "SG&A Margin"]
    valuation_metrics_df = analysis_actual_display[analysis_actual_display["metrics"].isin(valuation_metrics)].set_index("metrics")
    valuation_metrics_df = valuation_metrics_df.reindex([m for m in valuation_metrics if m in valuation_metrics_df.index])

    blank_cols = []
    for col in valuation_metrics_df.columns:
        values = valuation_metrics_df[col].astype(str).str.strip().str.lower()
        if values.isin(["-", "nan", "none", "n/a", "na", ""]).all():
            blank_cols.append(col)
    if blank_cols:
        valuation_metrics_df = valuation_metrics_df.drop(columns=blank_cols)

    report_data["valuation_metrics_table_html"] = format_dataframe_to_html_table(valuation_metrics_df, table_id="valuation-metrics")

    # Load and format Credit & Cashflow metrics from the provided CSV
    print("Loading Credit & Cashflow metrics from CSV...")
    credit_cashflow_df = load_credit_cashflow_metrics_from_csv(args.ratios_csv)
    if not credit_cashflow_df.empty:
        credit_cashflow_actual = filter_actual_years_only(credit_cashflow_df)
        credit_cashflow_formatted = credit_cashflow_actual.set_index("metrics")
        report_data["credit_cashflow_table_html"] = format_dataframe_to_html_table(credit_cashflow_formatted, table_id="credit-cashflow")
        print("✅ Successfully loaded and formatted Credit & Cashflow metrics from CSV")
    else:
        report_data["credit_cashflow_table_html"] = "<p>Credit & Cashflow metrics not available.</p>"
        print("❌ Failed to load Credit & Cashflow metrics from CSV")


    # Handle peer data for tables - fix the filtering issue
    if peer_ebitda_df is not None and not peer_ebitda_df.empty:
        print(f"Processing peer EBITDA data with shape: {peer_ebitda_df.shape}")
        print(f"Peer EBITDA columns: {peer_ebitda_df.columns.tolist()}")

        if 'year' in peer_ebitda_df.columns:
            peer_ebitda_df.set_index('year', inplace=True)

        # Peer EBITDA should show actual reported years only.
        # The peer generation step can create projected years, but those projections
        # are too volatile for cyclical companies and can distort the comparison table.
        actual_year_cols = [col for col in analysis_df.columns if isinstance(col, str) and col.endswith('A')]
        actual_years = set()
        for col in actual_year_cols:
            try:
                actual_years.add(int(col.replace('A', '')))
            except ValueError:
                pass

        if actual_years:
            peer_ebitda_df = peer_ebitda_df[peer_ebitda_df.index.astype(int).isin(actual_years)]

        print(f"Peer EBITDA index: {peer_ebitda_df.index.tolist()}")

        if not peer_ebitda_df.empty:
            # Display peer EBITDA in ₹ crore to match Indian market sources like Screener.
            # Raw Yahoo/FMP values are in rupees, so divide by 1e7.
            peer_ebitda_display = peer_ebitda_df.apply(pd.to_numeric, errors="coerce") / 1e7
            peer_ebitda_display = peer_ebitda_display.applymap(lambda x: "-" if pd.isna(x) else f"₹{x:,.0f} cr")
            peer_ebitda_display.index = [f"{int(y)}A" for y in peer_ebitda_df.index]
            report_data["peer_ebitda_table_html"] = format_dataframe_to_html_table(peer_ebitda_display.T, table_id="peer-ebitda-summary")
            print("✅ Successfully formatted peer EBITDA table in ₹ crore")
        else:
            report_data["peer_ebitda_table_html"] = "<p>Peer EBITDA data not available.</p>"
            print("❌ Peer EBITDA DataFrame is empty")
    else:
        report_data["peer_ebitda_table_html"] = "<p>Peer EBITDA data not available.</p>"
        print("❌ No peer EBITDA data provided")

    if peer_ev_ebitda_df is not None and not peer_ev_ebitda_df.empty:
        print(f"Processing peer EV/EBITDA data with shape: {peer_ev_ebitda_df.shape}")
        print(f"Peer EV/EBITDA columns: {peer_ev_ebitda_df.columns.tolist()}")

        if 'year' in peer_ev_ebitda_df.columns:
            peer_ev_ebitda_df.set_index('year', inplace=True)

        # Peer EV/EBITDA is already calculated from current EV and latest actual EBITDA.
        print(f"Peer EV/EBITDA index: {peer_ev_ebitda_df.index.tolist()}")

        if not peer_ev_ebitda_df.empty:
            # Replace negative EV/EBITDA with "N/M" (not meaningful — negative EBITDA), else format as "x.x x"
            peer_ev_ebitda_display = peer_ev_ebitda_df.copy()
            def _ev_ebitda_format(x):
                try:
                    x = float(x)
                    return "N/M" if x < 0 else f"{x:.1f}x"
                except Exception:
                    return clean_display_value(x)
            peer_ev_ebitda_display = peer_ev_ebitda_display.apply(lambda col: col.map(_ev_ebitda_format))
            report_data["peer_ev_ebitda_table_html"] = format_dataframe_to_html_table(peer_ev_ebitda_display.T, table_id="peer-ev-ebitda-summary")
            print("✅ Successfully formatted peer EV/EBITDA table")
        else:
            report_data["peer_ev_ebitda_table_html"] = "<p>Peer EV/EBITDA data not available.</p>"
            print("❌ Peer EV/EBITDA DataFrame is empty")
    else:
        report_data["peer_ev_ebitda_table_html"] = "<p>Peer EV/EBITDA data not available.</p>"
        print("❌ No peer EV/EBITDA data provided")

    # --- Generate Professional HTML Report (matching PDF structure) ---
    print("Generating professional HTML report (matching PDF structure)...")
    
    # Add additional data needed for professional template
    report_data['revenue_analysis_text'] = f"{report_data.get('company_name_full', 'The company')} has demonstrated consistent revenue performance over the analysis period. Revenue and EBITDA trends reflect the company's operational efficiency and market positioning."
    report_data['eps_analysis_text'] = f"{report_data.get('company_name_full', 'The company')}'s earnings trajectory reflects the company's profitability trends, while valuation multiples indicate market expectations for future growth."
    
    # Extract key figures from analysis_df
    if analysis_df is not None and not analysis_df.empty:
        years = [col for col in analysis_df.columns if col.endswith('A')]
        latest_year = years[-1] if years else None

        revenue_figures = {}
        eps_figures = {}

        if latest_year:
            for metric in ['Revenue', 'EBITDA', 'Revenue Growth']:
                row = analysis_df[analysis_df['metrics'] == metric]
                if not row.empty:
                    val = row[latest_year].values[0]
                    display_val = format_report_cell(val)
                    if display_val != "-":
                        revenue_figures[f"{metric} ({latest_year})"] = display_val

            for metric in ['EPS']:
                row = analysis_df[analysis_df['metrics'] == metric]
                if not row.empty:
                    val = row[latest_year].values[0]
                    if pd.isna(val):
                        continue
                    if metric == 'EPS':
                        display_val = format_inr_price(val)
                    if display_val != "-":
                        eps_figures[f"{metric} ({latest_year})"] = display_val

            current_forward_pe = clean_display_value(report_data.get('fwd_pe'))
            if current_forward_pe not in {"-", "0", "0.0", "0.0x"}:
                if not current_forward_pe.lower().endswith("x"):
                    try:
                        current_forward_pe = f"{float(current_forward_pe):.1f}x"
                    except (TypeError, ValueError):
                        pass
                eps_figures["Forward P/E (Current)"] = current_forward_pe

            # If EPS is missing for the latest actual year, use the most recent available actual EPS.
            if not any(k.startswith('EPS') for k in eps_figures):
                eps_row = analysis_df[analysis_df['metrics'] == 'EPS']
                if not eps_row.empty:
                    for year in reversed(years):
                        val = eps_row[year].values[0]
                        if pd.notna(val):
                            eps_figures[f"EPS ({year})"] = format_inr_price(val)
                            break

        report_data['revenue_key_figures'] = revenue_figures
        report_data['eps_key_figures'] = eps_figures
    
    # Generate professional HTML report
    professional_html_path = os.path.join(output_dir, f"Professional_Equity_Report_{args.company_ticker}.html")
    professional_html_content = render_professional_html_report(report_data)
    with open(professional_html_path, "w", encoding="utf-8") as f:
        f.write(professional_html_content)
    print(f"✅ Generated Professional HTML Report: {professional_html_path}")

    # --- Generate Combined HTML Report (all sections in one file) ---
    print("Generating combined HTML report (all sections in one file)...")
    combined_html_path = os.path.join(output_dir, f"Combined_Equity_Report_{args.company_ticker}.html")
    combined_html_content = render_combined_html_report(report_data)
    with open(combined_html_path, "w", encoding="utf-8") as f:
        f.write(combined_html_content)
    print(f"✅ Generated Combined HTML Report: {combined_html_path}")

    # --- Also render legacy HTML pages for backward compatibility ---
    print("Rendering legacy HTML pages...")
    templates = [HTML_TEMPLATE_PAGE_1, HTML_TEMPLATE_PAGE_2_FINANCIAL_SUMMARY, HTML_TEMPLATE_PAGE_3_PEER_COMPARISON]
    
    # Add Page 4 (Sensitivity & Catalyst) if enabled
    has_sensitivity_catalyst = (
        report_data.get('sensitivity_analysis') or 
        report_data.get('catalyst_analysis')
    )
    if has_sensitivity_catalyst:
        templates.append(HTML_TEMPLATE_PAGE_4_SENSITIVITY_CATALYST)
        print("✅ Sensitivity/Catalyst content detected, adding Page 4")
    
    # Disabled for cleaner interview-ready report
    has_news_charts = False
    
    for page_num, template in enumerate(templates, 1):
        page_path = os.path.join(output_dir, f"{args.html_report_prefix}_Page{page_num}_{args.company_ticker}.html")
        html_content = render_html_report(template, report_data)
        with open(page_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        print(f"Generated Page {page_num}: {page_path}")

    print(f"\n✅ Equity report generation complete!")
    print(f"📁 Reports saved to: {output_dir}")
    if auto_fetched_metrics:
        print(f"🤖 Market metadata automatically fetched from Yahoo Finance")


if __name__ == "__main__":
    main()
