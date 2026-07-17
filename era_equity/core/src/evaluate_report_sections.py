#!/usr/bin/env python
# coding: utf-8
"""Run ERA India's deterministic narrative quality gate."""

import argparse
import json
import os

import pandas as pd

from modules.section_evaluator import (
    OPTIONAL_SECTIONS,
    REQUIRED_SECTIONS,
    evaluate_report_sections,
    format_markdown_scorecard,
)


def _optional_csv(path):
    try:
        return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    except Exception as exc:
        print(f"Warning: could not load {path}: {exc}")
        return pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description="Evaluate non-valuation ERA India report narratives.")
    parser.add_argument("--analysis-dir", required=True)
    parser.add_argument("--strict", action="store_true", help="Exit with status 1 when a required section fails.")
    args = parser.parse_args()

    metrics = os.path.join(args.analysis_dir, "financial_metrics_and_forecasts.csv")
    if not os.path.exists(metrics):
        raise FileNotFoundError(f"Analysis CSV not found: {metrics}")

    data = {
        "financial_metrics": pd.read_csv(metrics),
        "peer_ebitda": _optional_csv(os.path.join(args.analysis_dir, "peer_ebitda_comparison.csv")),
        "peer_ev_ebitda": _optional_csv(os.path.join(args.analysis_dir, "peer_ev_ebitda_comparison.csv")),
    }
    texts = {}
    for section in (*REQUIRED_SECTIONS, *OPTIONAL_SECTIONS):
        path = os.path.join(args.analysis_dir, f"{section}.txt")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as handle:
                texts[section] = handle.read()

    report = evaluate_report_sections(texts, data)
    json_path = os.path.join(args.analysis_dir, "narrative_eval.json")
    markdown_path = os.path.join(args.analysis_dir, "narrative_eval.md")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    with open(markdown_path, "w", encoding="utf-8") as handle:
        handle.write(format_markdown_scorecard(report))

    print(format_markdown_scorecard(report))
    print(f"JSON: {json_path}")
    print(f"Scorecard: {markdown_path}")
    if args.strict and report["gate"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
