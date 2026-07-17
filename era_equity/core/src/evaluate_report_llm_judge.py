#!/usr/bin/env python
# coding: utf-8
"""Independent LLM-as-judge release gate for an ERA equity report.

The judge receives the report narratives, model table, and valuation audit. It
does not regenerate content and cannot pass a report merely because the prose
sounds confident.
"""

import argparse
import json
import os
import re
from pathlib import Path

import pandas as pd
from openai import OpenAI

from modules.common_utils import get_api_key, load_config


SECTIONS = (
    "tagline",
    "company_overview",
    "investment_overview",
    "valuation_overview",
    "risks",
    "competitor_analysis",
    "major_takeaways",
    "news_summary",
)


def _load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _extract_json(text):
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start >= 0 and end > start:
            return json.loads(cleaned[start:end + 1])
        raise


def _compact_valuation(audit):
    methods = []
    for method in audit.get("methods", []):
        assumptions = method.get("assumptions", {})
        methods.append({
            "method": method.get("method"),
            "eligible": method.get("eligible_for_synthesis"),
            "target_price": method.get("target_price"),
            "range": [method.get("low_estimate"), method.get("high_estimate")],
            "confidence": method.get("confidence"),
            "exclusion_reason": method.get("exclusion_reason"),
            "key_assumptions": {
                key: assumptions.get(key)
                for key in (
                    "Starting Revenue Growth", "Mature Revenue Growth",
                    "Terminal Growth", "WACC", "Beta",
                    "India Equity Risk Premium", "Tax Rate",
                    "Sales-to-Capital", "Net Debt Used", "Net Debt Source",
                    "Terminal Value Share", "Validation Status",
                    "Validation Warnings",
                )
                if key in assumptions
            },
        })
    return {"synthesis": audit.get("synthesis", {}), "methods": methods}


def _markdown(result):
    categories = result.get("category_scores", {})
    lines = [
        "# LLM Judge Release Gate",
        "",
        f"**Verdict:** {result.get('verdict', 'UNKNOWN')}  ",
        f"**Overall score:** {result.get('overall_score', 'N/A')}/100  ",
        "",
        "## Category scores",
        "",
    ]
    for name, score in categories.items():
        lines.append(f"- **{name.replace('_', ' ').title()}:** {score}/100")
    lines.extend(["", "## Critical issues", ""])
    issues = result.get("critical_issues", [])
    if not issues:
        lines.append("- None")
    for issue in issues:
        lines.append(
            f"- **{str(issue.get('severity', 'issue')).upper()} — "
            f"{issue.get('section', 'report')}:** {issue.get('finding', '')} "
            f"Fix: {issue.get('recommended_fix', '')}"
        )
    lines.extend(["", "## Strengths", ""])
    for strength in result.get("strengths", []):
        lines.append(f"- {strength}")
    lines.extend([
        "",
        "## Release recommendation",
        "",
        result.get("release_recommendation", "No recommendation returned."),
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Run an independent LLM judge on an ERA report.")
    parser.add_argument("--company-ticker", required=True)
    parser.add_argument("--company-name", required=True)
    parser.add_argument("--analysis-dir", required=True)
    parser.add_argument("--valuation-audit", required=True)
    parser.add_argument("--report-html", required=False)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config_file)
    api_key = get_api_key(config, "API_KEYS", "openai_api_key")
    base_url = config.get("API_KEYS", "openai_base_url", fallback=None)
    model = config.get(
        "API_KEYS",
        "openai_model",
        fallback=config.get("API_KEYS", "openai_model_name", fallback="google/gemini-2.5-flash"),
    )

    analysis_dir = Path(args.analysis_dir)
    metrics = pd.read_csv(analysis_dir / "financial_metrics_and_forecasts.csv")
    narratives = {}
    for section in SECTIONS:
        path = analysis_dir / f"{section}.txt"
        if path.exists():
            narratives[section] = path.read_text(encoding="utf-8")

    report_structure = {}
    if args.report_html and os.path.exists(args.report_html):
        html = Path(args.report_html).read_text(encoding="utf-8")
        report_structure = {
            "section_ids": re.findall(r'<section[^>]+id="([^"]+)"', html),
            "table_count": len(re.findall(r"<table\b", html, flags=re.IGNORECASE)),
            "chart_count": len(re.findall(r"<img\b", html, flags=re.IGNORECASE)),
            "has_sebi_disclosure": "not a SEBI-registered" in html,
            "legacy_brand_present": any(term in html for term in ("FinRobot", "AI4Finance", "AI EQUITY RESEARCH")),
        }

    evidence = {
        "company": {"name": args.company_name, "ticker": args.company_ticker},
        "financial_model": metrics.where(pd.notna(metrics), None).to_dict(orient="records"),
        "valuation": _compact_valuation(_load_json(args.valuation_audit)),
        "narratives": narratives,
        "report_structure": report_structure,
    }

    system_prompt = """You are an independent senior Indian sell-side equity-research editor and valuation reviewer. Grade the report only against the supplied evidence. Do not use confident tone as evidence and do not invent missing facts. Check period consistency, actual-versus-estimate labelling, numerical agreement between narratives and model data, valuation-method suitability, enterprise-to-equity bridge transparency, balanced risks, decision usefulness, professional structure, and disclosure. A valuation may be far from market price and still be valid; criticize unsupported assumptions or broken bridges, not mere market disagreement. Return valid JSON only."""
    user_prompt = """Evaluate this ERA equity-research release candidate. Score each category from 0 to 100: thesis_and_decision_usefulness, evidence_and_internal_consistency, financial_analysis, valuation_integrity, risk_balance, professional_structure, disclosures. Return exactly this JSON shape:
{
  "overall_score": 0,
  "verdict": "PASS|PASS_WITH_CHANGES|FAIL",
  "category_scores": {
    "thesis_and_decision_usefulness": 0,
    "evidence_and_internal_consistency": 0,
    "financial_analysis": 0,
    "valuation_integrity": 0,
    "risk_balance": 0,
    "professional_structure": 0,
    "disclosures": 0
  },
  "critical_issues": [
    {"severity": "critical|major|minor", "section": "section name", "finding": "specific finding", "evidence": "supplied evidence", "recommended_fix": "specific fix"}
  ],
  "strengths": ["specific strength"],
  "release_recommendation": "concise recommendation"
}

Release rule: PASS requires overall >= 85 and no critical/major issues. PASS_WITH_CHANGES is 75-84 or has major issues. Otherwise FAIL.

EVIDENCE:
""" + json.dumps(evidence, ensure_ascii=False)

    client = OpenAI(api_key=api_key, base_url=base_url)
    request = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        "max_tokens": 3500,
    }
    try:
        response = client.chat.completions.create(
            **request,
            response_format={"type": "json_object"},
        )
    except Exception:
        response = client.chat.completions.create(**request)

    result = _extract_json(response.choices[0].message.content)
    json_path = analysis_dir / "llm_judge_eval.json"
    markdown_path = analysis_dir / "llm_judge_eval.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    markdown_path.write_text(_markdown(result), encoding="utf-8")

    print(_markdown(result))
    print(f"JSON: {json_path}")
    print(f"Scorecard: {markdown_path}")
    major_or_critical = any(
        str(issue.get("severity", "")).lower() in {"major", "critical"}
        for issue in result.get("critical_issues", [])
    )
    passed = result.get("overall_score", 0) >= 85 and not major_or_critical
    if args.strict and not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
