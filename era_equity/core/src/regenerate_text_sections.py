#!/usr/bin/env python
# coding: utf-8
"""Regenerate selected report narratives from an existing analysis folder."""

import argparse
from datetime import datetime
import json
import os
import shutil

import pandas as pd

from modules.common_utils import get_api_key, load_config
from modules.section_evaluator import evaluate_section
from modules.text_generator_agents import generate_text_section


SUPPORTED_SECTIONS = {
    "tagline",
    "company_overview",
    "investment_overview",
    "valuation_overview",
    "risks",
    "competitor_analysis",
    "major_takeaways",
    "news_summary",
}


def _load_optional_csv(path):
    try:
        return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    except Exception as exc:
        print(f"Warning: could not load {path}: {exc}")
        return pd.DataFrame()


def _load_optional_json(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="Regenerate selected ERA India report text sections.")
    parser.add_argument("--company-ticker", required=True)
    parser.add_argument("--company-name", required=True)
    parser.add_argument("--analysis-dir", required=True)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--sections", nargs="+", required=True, choices=sorted(SUPPORTED_SECTIONS))
    args = parser.parse_args()

    config = load_config(args.config_file)
    api_key = get_api_key(config, "API_KEYS", "openai_api_key")
    base_url = config.get("API_KEYS", "openai_base_url", fallback=None)
    model = config.get(
        "API_KEYS",
        "openai_model",
        fallback=config.get("API_KEYS", "openai_model_name", fallback=None),
    )

    metrics_path = os.path.join(args.analysis_dir, "financial_metrics_and_forecasts.csv")
    if not os.path.exists(metrics_path):
        raise FileNotFoundError(f"Analysis CSV not found: {metrics_path}")

    data = {
        "financial_metrics": pd.read_csv(metrics_path),
        "peer_ebitda": _load_optional_csv(os.path.join(args.analysis_dir, "peer_ebitda_comparison.csv")),
        "peer_ev_ebitda": _load_optional_csv(os.path.join(args.analysis_dir, "peer_ev_ebitda_comparison.csv")),
        "retail_sentiment": _load_optional_json(os.path.join(args.analysis_dir, "retail_sentiment.json")),
        "forecast_config": _load_optional_json(os.path.join(args.analysis_dir, "analysis_summary.json")),
    }

    related_sections = {}
    for section in SUPPORTED_SECTIONS:
        path = os.path.join(args.analysis_dir, f"{section}.txt")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as handle:
                related_sections[section] = handle.read()

    for section in args.sections:
        print(f"Regenerating {section}...")
        text = generate_text_section(
            data,
            section,
            api_key,
            args.company_name,
            args.company_ticker,
            base_url=base_url,
            model=model,
        )
        output_path = os.path.join(args.analysis_dir, f"{section}.txt")
        candidate_context = dict(related_sections)
        candidate_context[section] = text
        evaluation = evaluate_section(section, text, data, candidate_context)
        print(
            f"Narrative eval: {evaluation['status']} "
            f"({evaluation['score']}/100, {evaluation['word_count']} words)"
        )
        for issue in evaluation["issues"]:
            print(f"  - {issue['severity'].upper()}: {issue['message']}")
        if evaluation["status"] == "FAIL":
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            rejected_path = os.path.join(args.analysis_dir, f"{section}.rejected_{timestamp}.txt")
            with open(rejected_path, "w", encoding="utf-8") as handle:
                handle.write(text)
            print(f"❌ Candidate rejected; existing section preserved: {rejected_path}")
            continue

        if os.path.exists(output_path):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = os.path.join(args.analysis_dir, f"{section}.backup_{timestamp}.txt")
            shutil.copy2(output_path, backup_path)
            print(f"🛟 Backup saved: {backup_path}")
        with open(output_path, "w", encoding="utf-8") as handle:
            handle.write(text)
        related_sections[section] = text
        print(f"✅ Saved {section}: {output_path}")


if __name__ == "__main__":
    main()
