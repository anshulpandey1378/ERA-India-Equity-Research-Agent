#!/usr/bin/env python
# coding: utf-8
"""Self-contained ERA public equity research report renderer."""

import re
from datetime import datetime

from modules.html_template_professional import (
    _derive_rating,
    _markdown_to_html,
    format_key_figures_html,
    format_risks_to_html,
    format_takeaways_to_html,
    format_valuation_breakdown_html,
)


def _era_fragment(html: str) -> str:
    """Normalize inherited content fragments into the ERA visual system."""
    replacements = {
        "#6366f1": "#0f766e",
        "#4f46e5": "#0f766e",
        "#eef2ff": "#e7f5f2",
        "#f5f3ff": "#f4f7f9",
        "#a5b4fc": "#70bdb2",
        "#0f172a": "#0b1f33",
        "#1e293b": "#172536",
        "#334155": "#33475a",
        "#64748b": "#607184",
        "#94a3b8": "#8492a0",
        "font-size:0.875rem": "font-size:10.5px",
        "font-size:0.85rem": "font-size:9.5px",
        "font-size:0.825rem": "font-size:10px",
        "border-radius:0.75rem": "border-radius:2px",
        "border-radius:0.5rem": "border-radius:2px",
    }
    for source, target in replacements.items():
        html = html.replace(source, target)
    return html.replace("—", "-").replace("–", "-")


def _parse_number(value):
    try:
        cleaned = re.sub(r"[^0-9.\-]", "", str(value or ""))
        return float(cleaned) if cleaned not in {"", "-", "."} else None
    except (TypeError, ValueError):
        return None


def _upside(share_price, target_price):
    current = _parse_number(share_price)
    target = _parse_number(target_price)
    if current is None or target is None or current <= 0:
        return "N/A", "neutral"
    value = ((target / current) - 1) * 100
    return f"{value:+.1f}%", "positive" if value > 0 else "negative" if value < 0 else "neutral"


def _chart_card(path, alt_text, caption):
    if not path:
        return ""
    src = str(path)
    if not re.match(r"^(?:https?:|data:|file:)", src, flags=re.IGNORECASE):
        src = src.replace("\\", "/").rsplit("/", 1)[-1]
    return (
        '<div class="chart-card">'
        f'<img src="{src}" alt="{alt_text}">'
        f'<div class="caption">{caption}</div>'
        '</div>'
    )


ERA_REPORT_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{company_name_full} ({company_ticker}) - ERA Equity Research</title>
    <style>
        :root {{
            --navy: #0b1f33;
            --navy-2: #123451;
            --teal: #0f766e;
            --teal-soft: #e7f5f2;
            --amber: #c9782c;
            --ink: #172536;
            --muted: #607184;
            --line: #d8e0e7;
            --panel: #f4f7f9;
            --danger: #b42318;
            --positive: #087a5b;
        }}
        * {{ box-sizing: border-box; }}
        html {{ background: #e9eef2; }}
        body {{
            margin: 0;
            color: var(--ink);
            background: #ffffff;
            font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
            -webkit-font-smoothing: antialiased;
        }}
        @page {{ size: A4; margin: 11mm 12mm 13mm; }}
        .report {{ width: 100%; max-width: 1040px; margin: 0 auto; background: #ffffff; }}
        .masthead {{
            padding: 22px 34px 26px;
            color: #ffffff;
            background: linear-gradient(118deg, var(--navy) 0%, #102d47 65%, #0f4f55 100%);
            border-bottom: 5px solid var(--teal);
        }}
        .masthead-top {{ display: flex; justify-content: space-between; gap: 18px; align-items: center; margin-bottom: 24px; }}
        .brand {{ display: flex; gap: 10px; align-items: center; }}
        .brand-mark {{
            width: 38px; height: 38px; display: grid; place-items: center;
            border: 1px solid rgba(255,255,255,0.55); border-radius: 5px;
            font-size: 12px; font-weight: 800; letter-spacing: 0.08em;
        }}
        .brand-name {{ font-size: 15px; font-weight: 760; letter-spacing: 0.13em; }}
        .brand-sub {{ margin-top: 2px; color: #a9c5ce; font-size: 9px; letter-spacing: 0.16em; text-transform: uppercase; }}
        .report-meta {{ text-align: right; color: #c6d5df; font-size: 10px; line-height: 1.5; }}
        .company-header {{ display: grid; grid-template-columns: minmax(0, 1fr) 150px; gap: 28px; align-items: end; }}
        .eyebrow {{ color: #7ed0c4; font-size: 10px; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase; }}
        h1 {{ margin: 6px 0 5px; color: #ffffff; font-size: 30px; line-height: 1.08; font-weight: 720; letter-spacing: -0.025em; }}
        .company-subtitle {{ color: #b8c9d5; font-size: 12px; }}
        .rating-panel {{ text-align: right; border-left: 1px solid rgba(255,255,255,0.24); padding-left: 22px; }}
        .rating-label {{ color: #a9bdc9; font-size: 9px; letter-spacing: 0.12em; text-transform: uppercase; }}
        .rating-value {{ margin-top: 5px; font-size: 21px; font-weight: 780; }}
        .recommendation-strip {{
            display: grid; grid-template-columns: repeat(5, minmax(0, 1fr));
            border: 1px solid var(--line); border-top: 0;
        }}
        .recommendation-cell {{ min-width: 0; padding: 12px 14px; border-right: 1px solid var(--line); }}
        .recommendation-cell:last-child {{ border-right: 0; }}
        .label {{ color: var(--muted); font-size: 9px; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase; }}
        .value {{ margin-top: 3px; color: var(--navy); font-size: 17px; font-weight: 730; white-space: nowrap; }}
        .note {{ margin-top: 2px; color: #8795a3; font-size: 8px; }}
        .market-strip {{
            display: grid; grid-template-columns: repeat(6, minmax(0, 1fr));
            margin-bottom: 24px; background: var(--panel); border-bottom: 1px solid var(--line);
        }}
        .market-item {{ padding: 10px 12px; border-right: 1px solid var(--line); }}
        .market-item:last-child {{ border-right: 0; }}
        .market-value {{ margin-top: 2px; color: var(--ink); font-size: 11px; font-weight: 650; }}
        main {{ padding: 22px 34px 38px; }}
        .section {{ margin: 0 0 27px; }}
        .kicker {{ margin-bottom: 5px; color: var(--teal); font-size: 9px; font-weight: 750; letter-spacing: 0.12em; text-transform: uppercase; }}
        h2 {{
            display: flex; align-items: center; gap: 10px;
            margin: 0 0 13px; padding-bottom: 7px;
            color: var(--navy); font-size: 15px; font-weight: 760; letter-spacing: 0.025em; text-transform: uppercase;
            border-bottom: 2px solid var(--navy);
        }}
        h2::after {{ content: ''; height: 2px; flex: 1; background: var(--teal); opacity: 0.35; }}
        h3 {{ margin: 17px 0 8px; padding-bottom: 4px; color: var(--navy); font-size: 12px; font-weight: 750; border-bottom: 1px solid var(--line); }}
        .intro {{ margin: -5px 0 12px; color: var(--muted); font-size: 10px; line-height: 1.5; }}
        .body-text, .body-text p {{ color: #33475a; font-size: 10.5px; line-height: 1.58; }}
        .body-text p {{ margin: 0 0 6px; }}
        .thesis {{ padding: 15px 17px; background: linear-gradient(135deg, #edf7f5 0%, #f7fafb 100%); border: 1px solid #bfddd8; border-left: 5px solid var(--teal); }}
        .thesis .body-text, .thesis p {{ color: #173c3d; font-size: 11.5px; font-weight: 520; }}
        .two-column {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 16px; align-items: start; }}
        .card {{ padding: 13px; background: var(--panel); border: 1px solid var(--line); }}
        .statement-grid {{ display: grid; grid-template-columns: 1fr; gap: 16px; }}
        .statement {{ padding: 12px; background: #ffffff; border: 1px solid var(--line); }}
        .statement-head {{ display: flex; justify-content: space-between; align-items: baseline; gap: 12px; margin-bottom: 7px; }}
        .statement-title {{ color: var(--navy); font-size: 11px; font-weight: 750; letter-spacing: 0.04em; text-transform: uppercase; }}
        .unit {{ color: var(--muted); font-size: 8px; }}
        .table-wrap {{ width: 100%; overflow-x: auto; }}
        table {{ width: 100% !important; border-collapse: collapse !important; font-size: 9px !important; border: 1px solid var(--line); }}
        table thead tr, .data-table th {{ background: var(--navy) !important; color: #ffffff !important; }}
        table th {{ padding: 5px 6px !important; font-size: 8px !important; font-weight: 650 !important; }}
        table td {{ padding: 4px 6px !important; border-bottom: 1px solid var(--line) !important; }}
        .chart-card {{ margin-top: 10px; padding: 10px; text-align: center; background: #ffffff; border: 1px solid var(--line); }}
        .chart-card img {{ display: block; max-width: 100%; height: auto; margin: 0 auto; }}
        .caption, .source {{ margin-top: 6px; color: #8492a0; font-size: 8px; line-height: 1.4; }}
        .risk {{ border-left: 4px solid var(--danger); }}
        .takeaway {{ border-left: 4px solid var(--teal); }}
        .peer-evidence {{ margin-top: 17px; }}
        .positive {{ color: var(--positive); }}
        .negative {{ color: var(--danger); }}
        .neutral {{ color: var(--amber); }}
        footer {{ margin-top: 28px; padding-top: 12px; color: var(--muted); border-top: 2px solid var(--navy); }}
        .footer-brand {{ color: var(--navy); font-size: 10px; font-weight: 760; letter-spacing: 0.08em; }}
        .footer-copy {{ margin-top: 6px; font-size: 8px; line-height: 1.5; }}
        .footer-meta {{ margin-top: 7px; color: #8492a0; font-size: 8px; }}
        @media print {{
            html, body {{ background: #ffffff; }}
            body {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
            .report {{ width: auto; max-width: none; }}
            .page-break {{ page-break-before: always; }}
            .statement, .card, .chart-card, .peer-evidence {{ break-inside: avoid; }}
        }}
        @media (max-width: 760px) {{
            main, .masthead {{ padding-left: 18px; padding-right: 18px; }}
            .company-header, .two-column {{ grid-template-columns: 1fr; }}
            .rating-panel {{ padding: 12px 0 0; text-align: left; border-left: 0; border-top: 1px solid rgba(255,255,255,0.24); }}
            .recommendation-strip {{ grid-template-columns: repeat(2, 1fr); }}
            .recommendation-cell {{ border-bottom: 1px solid var(--line); }}
            .market-strip {{ grid-template-columns: repeat(2, 1fr); }}
        }}
    </style>
</head>
<body>
    <div class="report">
        <header class="masthead">
            <div class="masthead-top">
                <div class="brand">
                    <div class="brand-mark">ERA</div>
                    <div><div class="brand-name">ERA</div><div class="brand-sub">Equity Research</div></div>
                </div>
                <div class="report-meta">Fundamental Research<br>{report_date}</div>
            </div>
            <div class="company-header">
                <div>
                    <div class="eyebrow">Company Research | 12-Month View</div>
                    <h1>{company_name_full}</h1>
                    <div class="company-subtitle">{company_ticker} | {sector} | {industry}</div>
                </div>
                <div class="rating-panel"><div class="rating-label">ERA View</div><div class="rating-value">{rating}</div></div>
            </div>
        </header>

        <div class="recommendation-strip">
            <div class="recommendation-cell"><div class="label">Current Price</div><div class="value">{share_price}</div><div class="note">As of {closing_price_date}</div></div>
            <div class="recommendation-cell"><div class="label">Target Price</div><div class="value">{target_price}</div><div class="note">12-month model value</div></div>
            <div class="recommendation-cell"><div class="label">Implied Return</div><div class="value {upside_class}">{upside_display}</div><div class="note">Target versus current price</div></div>
            <div class="recommendation-cell"><div class="label">Market Capitalization</div><div class="value">{market_cap}</div><div class="note">Latest available market data</div></div>
            <div class="recommendation-cell"><div class="label">52-Week Range</div><div class="value">{week_52_range}</div><div class="note">Market reference</div></div>
        </div>

        <div class="market-strip">
            <div class="market-item"><div class="label">Forward P/E</div><div class="market-value">{fwd_pe}</div></div>
            <div class="market-item"><div class="label">Price / Book</div><div class="market-value">{pb_ratio}</div></div>
            <div class="market-item"><div class="label">ROE</div><div class="market-value">{roe}</div></div>
            <div class="market-item"><div class="label">Dividend Yield</div><div class="market-value">{dividend_yield}</div></div>
            <div class="market-item"><div class="label">Sector</div><div class="market-value">{sector}</div></div>
            <div class="market-item"><div class="label">Industry</div><div class="market-value">{industry}</div></div>
        </div>

        <main>
            <section class="section" id="investment-case">
                <div class="kicker">Decision View</div><h2>Investment Case</h2>
                <div class="thesis"><div class="body-text">{tagline}</div></div>
                <div class="two-column" style="margin-top:16px;">
                    <div><h3 style="margin-top:0;">Investment Overview</h3><div class="body-text">{investment_overview}</div></div>
                    <div><h3 style="margin-top:0;">Company Profile</h3><div class="body-text">{company_overview}</div></div>
                </div>
            </section>

            <section class="section page-break" id="earnings-outlook">
                <div class="kicker">Operating Model</div><h2>Earnings and Outlook</h2>
                <p class="intro">Actual periods are marked A. ERA model estimates are marked E.</p>
                <div class="statement">
                    <div class="statement-head"><div class="statement-title">Key Financial Forecasts</div><div class="unit">INR crore unless stated</div></div>
                    <div class="table-wrap">{financial_forecast_table_html}</div>
                    <div class="source">Source: Company filings and ERA estimates.</div>
                </div>
                <div class="two-column" style="margin-top:16px;">
                    <div><div class="card"><h3 style="margin-top:0;">Revenue and EBITDA</h3><div class="body-text">{revenue_analysis_text}</div>{revenue_key_figures_html}</div>{revenue_chart_html}</div>
                    <div><div class="card"><h3 style="margin-top:0;">Earnings and Multiples</h3><div class="body-text">{eps_analysis_text}</div>{eps_key_figures_html}</div>{eps_chart_html}</div>
                </div>
            </section>

            <section class="section page-break" id="financial-statements">
                <div class="kicker">Reported Fundamentals</div><h2>Financial Statements</h2>
                <p class="intro">Condensed historical statements are presented from reported company data. Forecast-only line items are not fabricated.</p>
                <div class="statement-grid">
                    <div class="statement"><div class="statement-head"><div class="statement-title">Profit and Loss</div><div class="unit">INR crore except per share data</div></div><div class="table-wrap">{income_statement_table_html}</div></div>
                    <div class="statement"><div class="statement-head"><div class="statement-title">Balance Sheet</div><div class="unit">INR crore</div></div><div class="table-wrap">{balance_sheet_table_html}</div></div>
                    <div class="statement"><div class="statement-head"><div class="statement-title">Cash Flow</div><div class="unit">INR crore</div></div><div class="table-wrap">{cash_flow_table_html}</div></div>
                    <div class="statement"><div class="statement-head"><div class="statement-title">Credit and Ratio Snapshot</div><div class="unit">Reported periods</div></div><div class="table-wrap">{credit_cashflow_table_html}</div></div>
                </div>
                <div class="source">Source: Company filings and standardized market-data statements. Values may reflect provider classification and rounding.</div>
            </section>

            <section class="section page-break" id="valuation">
                <div class="kicker">Method Selection and Price Target</div><h2>Valuation</h2>
                <div class="body-text">{valuation_overview}</div>
                {valuation_breakdown_html}
                <div class="peer-evidence">
                    <h3>Contextual Peer Evidence</h3>
                    <p class="intro">Peer multiples are shown for market context. They receive valuation weight only when the method passes ERA's business-suitability, data-quality, and dispersion gates.</p>
                    <div class="two-column"><div class="table-wrap">{peer_ev_ebitda_table_html}</div><div>{ev_ebitda_chart_html}</div></div>
                </div>
            </section>

            <section class="section" id="positioning-risk">
                <div class="kicker">Positioning and Monitoring</div><h2>Competitive Position and Risk</h2>
                <div class="two-column">
                    <div><h3 style="margin-top:0;">Competitive Analysis</h3><div class="body-text">{competitor_analysis}</div></div>
                    <div><h3 style="margin-top:0;">Peer EBITDA History</h3><div class="table-wrap">{peer_ebitda_table_html}</div></div>
                </div>
                <div class="two-column" style="margin-top:16px;">
                    <div class="card risk"><h3 style="margin-top:0;">Key Risks</h3>{risks_html}</div>
                    <div class="card takeaway"><h3 style="margin-top:0;">Key Takeaways</h3>{major_takeaways_html}</div>
                </div>
            </section>

            <footer>
                <div class="footer-brand">ERA | EQUITY RESEARCH</div>
                <div class="footer-copy">{disclaimer_text}</div>
                <div class="footer-copy">ERA is an independent research demonstration and is not a SEBI-registered research analyst or investment adviser. This report is educational and should not be treated as a recommendation to buy, sell, or hold any security. Investors should verify information independently and consider their objectives and risk profile.</div>
                <div class="footer-meta">Research framework: {research_source} | Data: {data_source_text} | Generated: {report_generated_time}</div>
            </footer>
        </main>
    </div>
</body>
</html>
"""


def render_professional_html_report(data: dict) -> str:
    """Render the public ERA research report."""
    raw_rating = str(data.get("rating") or "N/A").replace("_", " ").upper()
    derived_rating = _derive_rating(
        data.get("share_price", "N/A"),
        data.get("target_price", "N/A"),
        raw_rating,
        data.get("valuation_synthesis", {}),
    )
    upside_display, upside_class = _upside(data.get("share_price"), data.get("target_price"))

    report_data = {
        "company_name_full": data.get("company_name_full", "Company"),
        "company_ticker": data.get("company_ticker", "TICKER"),
        "sector": data.get("sector", "Diversified"),
        "industry": data.get("industry", "Not classified"),
        "rating": str(derived_rating).replace("_", " ").upper(),
        "share_price": data.get("share_price", "N/A"),
        "target_price": data.get("target_price", "N/A"),
        "upside_display": upside_display,
        "upside_class": upside_class,
        "report_date": data.get("report_date", datetime.now().strftime("%B %d, %Y")),
        "closing_price_date": data.get("closing_price_date", data.get("report_date", "N/A")),
        "market_cap": data.get("market_cap", "N/A"),
        "week_52_range": data.get("52w_range", data.get("week_52_range", "N/A")),
        "fwd_pe": data.get("fwd_pe", "N/A"),
        "pb_ratio": data.get("pb_ratio", "N/A"),
        "roe": data.get("roe", "N/A"),
        "dividend_yield": data.get("dividend_yield", "N/A"),
        "tagline": _era_fragment(_markdown_to_html(data.get("tagline", "Investment thesis not available."))),
        "investment_overview": _era_fragment(_markdown_to_html(data.get("investment_overview", "Investment overview not available."))),
        "company_overview": _era_fragment(_markdown_to_html(data.get("company_overview", "Company profile not available."))),
        "revenue_analysis_text": data.get("revenue_analysis_text", "Revenue analysis not available."),
        "eps_analysis_text": data.get("eps_analysis_text", "Earnings analysis not available."),
        "revenue_key_figures_html": _era_fragment(format_key_figures_html(data.get("revenue_key_figures", {}))),
        "eps_key_figures_html": _era_fragment(format_key_figures_html(data.get("eps_key_figures", {}))),
        "revenue_chart_html": _chart_card(data.get("revenue_chart_path"), "Revenue and EBITDA trend", "Revenue and EBITDA trend. Source: company filings and ERA estimates."),
        "eps_chart_html": _chart_card(data.get("eps_pe_chart_path"), "EPS and valuation trend", "EPS and valuation trend. Source: company filings and market data."),
        "ev_ebitda_chart_html": _chart_card(
            data.get("ev_ebitda_chart_path"),
            "Peer EV/EBITDA comparison",
            "Context only; excluded observations are not used in the target-price synthesis.",
        ),
        "financial_forecast_table_html": data.get("financial_forecast_table_html", "<p>Forecast summary not available.</p>"),
        "income_statement_table_html": data.get("income_statement_table_html", "<p>Income statement not available.</p>"),
        "balance_sheet_table_html": data.get("balance_sheet_table_html", "<p>Balance sheet not available.</p>"),
        "cash_flow_table_html": data.get("cash_flow_table_html", "<p>Cash flow statement not available.</p>"),
        "credit_cashflow_table_html": data.get("credit_cashflow_table_html", "<p>Credit ratios not available.</p>"),
        "valuation_overview": _era_fragment(_markdown_to_html(data.get("valuation_overview", "Valuation analysis not available."))),
        "valuation_breakdown_html": _era_fragment(format_valuation_breakdown_html(data.get("valuation_analysis", {}))),
        "peer_ev_ebitda_table_html": data.get("peer_ev_ebitda_table_html", "<p>Peer valuation data not available.</p>"),
        "competitor_analysis": _era_fragment(_markdown_to_html(data.get("competitor_analysis", "Competitive analysis not available."))),
        "peer_ebitda_table_html": data.get("peer_ebitda_table_html", "<p>Peer EBITDA data not available.</p>"),
        "risks_html": _era_fragment(format_risks_to_html(data.get("risks", ""))),
        "major_takeaways_html": _era_fragment(format_takeaways_to_html(data.get("major_takeaways", ""))),
        "disclaimer_text": data.get("disclaimer_text", "This document is for informational and educational purposes only."),
        "research_source": data.get("research_source", "ERA fundamental research and valuation framework"),
        "data_source_text": data.get("data_source_text", "Company filings, Yahoo Finance, and ERA estimates"),
        "report_generated_time": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    try:
        return ERA_REPORT_TEMPLATE.format(**report_data).replace("$", "₹")
    except KeyError as exc:
        return f"<html><body><h1>Report rendering error</h1><p>Missing field: {exc}</p></body></html>"
