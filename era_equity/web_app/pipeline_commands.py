"""Build the same CLI pipeline for web-app and terminal report generation."""

from __future__ import annotations

import os


def normalize_indian_ticker(ticker):
    """Default a bare Indian equity symbol to its NSE Yahoo Finance suffix."""
    normalized = str(ticker or "").strip().upper()
    if not normalized or normalized.startswith("^") or "." in normalized:
        return normalized
    return f"{normalized}.NS"


def build_analysis_command(req, python_exe, src_dir, config_file, analysis_output_dir):
    command = [
        python_exe,
        os.path.join(src_dir, "generate_financial_analysis.py"),
        "--company-ticker", req.ticker,
        "--company-name", req.company_name,
        "--years-limit", str(req.years_limit),
        "--forecast-years", str(req.forecast_years),
        "--nominal-gdp-growth", str(req.nominal_gdp_growth),
        "--terminal-growth", str(req.terminal_growth),
        "--margin-improvement", str(req.margin_improvement),
        "--output-dir", analysis_output_dir,
    ]

    # These remain available for an intentional analyst override, but the web
    # app no longer injects the old 5% / 6% / 4% defaults automatically.
    manual_growth_overrides = {
        "--revenue-growth-2025": req.revenue_growth_2025,
        "--revenue-growth-2026": req.revenue_growth_2026,
        "--revenue-growth-2027": req.revenue_growth_2027,
    }
    for flag, value in manual_growth_overrides.items():
        if value is not None:
            command.extend([flag, str(value)])

    if req.peers:
        command.append("--peer-tickers")
        command.extend(req.peers)
    if req.generate_text:
        command.append("--generate-text-sections")
    if req.enable_sensitivity_analysis:
        command.append("--enable-sensitivity-analysis")
    if req.enable_catalyst_analysis:
        command.append("--enable-catalyst-analysis")
    if req.enable_enhanced_news:
        command.append("--enable-enhanced-news")

    command.extend(["--config-file", config_file])
    return command


def build_report_command(req, python_exe, src_dir, config_file, analysis_output_dir, report_output_dir):
    command = [
        python_exe,
        os.path.join(src_dir, "create_equity_report.py"),
        "--company-ticker", req.ticker,
        "--company-name", req.company_name,
        "--analysis-csv", os.path.join(analysis_output_dir, "financial_metrics_and_forecasts.csv"),
        "--ratios-csv", os.path.join(analysis_output_dir, "ratios_raw_data.csv"),
        "--tagline-file", os.path.join(analysis_output_dir, "tagline.txt"),
        "--company-overview-file", os.path.join(analysis_output_dir, "company_overview.txt"),
        "--investment-overview-file", os.path.join(analysis_output_dir, "investment_overview.txt"),
        "--valuation-overview-file", os.path.join(analysis_output_dir, "valuation_overview.txt"),
        "--risks-file", os.path.join(analysis_output_dir, "risks.txt"),
        "--competitor-analysis-file", os.path.join(analysis_output_dir, "competitor_analysis.txt"),
        "--major-takeaways-file", os.path.join(analysis_output_dir, "major_takeaways.txt"),
        "--output-dir", report_output_dir,
        "--config-file", config_file,
    ]

    optional_file_flags = {
        "--news-summary-file": "news_summary.txt",
        "--retail-sentiment-file": "retail_sentiment.json",
        "--sensitivity-analysis-file": "sensitivity_analysis.json",
        "--catalyst-analysis-file": "catalyst_analysis.json",
        "--enhanced-news-file": "enhanced_news.json",
    }
    for flag, filename in optional_file_flags.items():
        path = os.path.join(analysis_output_dir, filename)
        if os.path.exists(path):
            command.extend([flag, path])

    if req.enable_enhanced_charts:
        command.append("--enable-enhanced-charts")
    if req.enable_valuation_analysis:
        command.append("--enable-valuation-analysis")
    if req.peers:
        command.extend([
            "--peer-ebitda-csv", os.path.join(analysis_output_dir, "peer_ebitda_comparison.csv"),
            "--peer-ev-ebitda-csv", os.path.join(analysis_output_dir, "peer_ev_ebitda_comparison.csv"),
            "--peer-pe-csv", os.path.join(analysis_output_dir, "peer_forward_pe_comparison.csv"),
        ])

    # Do not add --enable-text-regeneration here. The analysis step already
    # generated the text, and a second pass was the main app/terminal mismatch.
    return command


def build_pdf_command(req, python_exe, src_dir, report_output_dir):
    """Convert the canonical terminal HTML report instead of rebuilding it."""
    stem = f"Professional_Equity_Report_{req.ticker}"
    return [
        python_exe,
        os.path.join(src_dir, "convert_professional_html_to_pdf.py"),
        "--html-file", os.path.join(report_output_dir, f"{stem}.html"),
        "--output-file", os.path.join(report_output_dir, f"{stem}.pdf"),
    ]
