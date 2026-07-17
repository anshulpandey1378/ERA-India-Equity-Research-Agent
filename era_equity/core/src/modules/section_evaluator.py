#!/usr/bin/env python
# coding: utf-8
"""Deterministic purpose-and-evidence evaluation for report narratives.

Valuation is intentionally excluded.  The valuation engine has its own domain
tests and should not be declared sound merely because its prose reads well.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from modules.text_generator_agents import _build_evidence_contract, _validate_generated_text


REQUIRED_SECTIONS = (
    "company_overview",
    "investment_overview",
    "risks",
    "competitor_analysis",
    "major_takeaways",
)
OPTIONAL_SECTIONS = ("tagline", "news_summary")

WORD_RANGES = {
    "tagline": (45, 130),
    "company_overview": (220, 450),
    "investment_overview": (170, 330),
    "risks": (250, 700),
    "competitor_analysis": (150, 350),
    "major_takeaways": (100, 400),
    "news_summary": (100, 350),
}


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", (text or "").lower())


def _issue(code: str, message: str, severity: str = "error") -> Dict[str, str]:
    return {"code": code, "severity": severity, "message": message}


def _contains(text: str, pattern: str) -> bool:
    return bool(re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE))


def _bullet_count(text: str) -> int:
    markdown = len(re.findall(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+", text or ""))
    numbered_inline = len(re.findall(r"(?:^|\s)\([1-9]\)\s+", text or ""))
    return max(markdown, numbered_inline)


def _heading_count(text: str) -> int:
    markdown = len(re.findall(r"(?m)^\s*#{1,4}\s+\S", text or ""))
    bold = len(re.findall(r"(?m)^\s*\*\*[^*]+\*\*\s*:?", text or ""))
    return max(markdown, bold)


def _content_tokens(text: str) -> set:
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "has", "have", "its", "company", "ltd", "limited", "inr", "actual", "estimate",
        "estimated", "reliance", "industries", "ns",
    }
    return {word for word in _words(text) if len(word) > 3 and word not in stop}


def _overlap(left: str, right: str) -> float:
    a, b = _content_tokens(left), _content_tokens(right)
    return len(a & b) / max(1, min(len(a), len(b)))


def evaluate_section(
    section: str,
    text: str,
    data: Dict,
    related_sections: Optional[Dict[str, str]] = None,
) -> Dict:
    """Evaluate one narrative section without asking an LLM to grade itself."""
    related_sections = related_sections or {}
    text = (text or "").strip()
    lowered = text.lower()
    issues: List[Dict[str, str]] = []
    _, facts = _build_evidence_contract(data)

    if section == "news_summary" and _contains(lowered, r"no recent news (?:is )?available"):
        return {
            "section": section,
            "required": False,
            "status": "SKIP",
            "score": None,
            "word_count": len(_words(text)),
            "issues": [_issue("news_unavailable", "News was unavailable; this optional section was not evaluated.", "warning")],
        }

    if not text:
        issues.append(_issue("empty", "Section is empty."))
    else:
        minimum, maximum = WORD_RANGES.get(section, (40, 700))
        count = len(_words(text))
        if count < minimum:
            issues.append(_issue("too_short", f"Section has {count} words; minimum is {minimum}."))
        elif count > maximum:
            issues.append(_issue("too_long", f"Section has {count} words; maximum is {maximum}.", "warning"))

        for violation in _validate_generated_text(text, section, facts):
            issues.append(_issue("evidence_integrity", violation))

    if section == "company_overview" and text:
        if not _contains(lowered, r"business model|operat(?:es|ions)|products?|services?|segment"):
            issues.append(_issue("missing_business_architecture", "Explain how the company makes money and its main businesses."))
        if _contains(lowered, r"\bpeers?\b|ev/ebitda"):
            issues.append(_issue("peer_content_misplaced", "Peer and multiple comparisons belong in Competitive Landscape, not Company Overview."))
        if _contains(lowered, r"forecast eps.*(?:unavailable|not available)|missing (?:forecast )?eps|data (?:is )?not available"):
            issues.append(_issue("model_limitation_misplaced", "Model-data limitations do not belong in Company Overview."))
        if _contains(lowered, r"\bdominant\b|market leader|leading position") and not _contains(lowered, r"market share.{0,25}\d"):
            issues.append(_issue("unsupported_market_position", "Leadership/dominance needs quantified market-share evidence."))
        if _contains(lowered, r"target price|\b(?:buy|hold|sell) rating\b|implied upside|fair value"):
            issues.append(_issue("valuation_misplaced", "Valuation conclusions do not belong in Company Overview."))

    elif section == "investment_overview" and text:
        if not _contains(lowered, r"driven by|growth driver|demand|capacity|expansion|launch|volume|pricing|market share|subscriber|store|pipeline"):
            issues.append(_issue("missing_growth_drivers", "Name company-specific operating drivers, not only forecast outputs."))
        if not _contains(lowered, r"risk|watch|monitor|catalyst|depends|execution|subject to|while"):
            issues.append(_issue("missing_investment_debate", "Include what could change the thesis: a catalyst, dependency, or risk."))
        if _contains(lowered, r"forecast eps.*(?:unavailable|not available)|data (?:is )?not available"):
            issues.append(_issue("model_limitation_misplaced", "Do not use the investment case to narrate missing model fields."))
        overview = related_sections.get("company_overview", "")
        overlap = _overlap(text, overview) if overview else 0.0
        if overlap > 0.55:
            issues.append(_issue("section_repetition", f"Investment Overview repeats {overlap:.0%} of Company Overview's key vocabulary."))

    elif section == "risks" and text:
        count = _bullet_count(text)
        if count < 5:
            issues.append(_issue("insufficient_risks", f"Found {count} structured risks; five distinct risks are required."))
        mechanisms = re.findall(r"revenue|margin|cash flow|capital requirement|capex|valuation|interest expense|profit", lowered)
        if len(mechanisms) < 5:
            issues.append(_issue("weak_risk_transmission", "Each risk should connect to a financial transmission mechanism."))

    elif section == "competitor_analysis" and text:
        overview = related_sections.get("company_overview", "").lower()
        is_diversified = _contains(overview, r"diversified|conglomerate|multiple (?:businesses|segments|sectors)")
        if is_diversified and not _contains(lowered, r"scope|partial|only part|not directly comparable|limitation|segment-level"):
            issues.append(_issue("missing_peer_scope", "A diversified company needs an explicit peer-set scope limitation."))
        if not _contains(lowered, r"peer|compar"):
            issues.append(_issue("missing_peer_comparison", "Identify the peer set and explain what the comparison does and does not show."))

    elif section == "major_takeaways" and text:
        headings = _heading_count(text)
        if headings < 4:
            issues.append(_issue("takeaway_structure", f"Found {headings} clear takeaway headings; four are required."))
        if not _contains(lowered, r"revenue") or not _contains(lowered, r"ebitda margin"):
            issues.append(_issue("missing_core_takeaway", "Takeaways must cover both revenue and EBITDA-margin direction."))

    elif section == "tagline" and text:
        sentences = [item for item in re.split(r"(?<=[.!?])\s+", text) if item.strip()]
        if not 2 <= len(sentences) <= 4:
            issues.append(_issue("thesis_structure", f"Investment thesis should be three concise sentences; found {len(sentences)}."))
        if not facts.get("valuation_available") and _contains(lowered, r"p/e|pe ratio|ev/ebitda"):
            issues.append(_issue("prevaluation_multiple", "Pre-valuation thesis contains a multiple that can become stale.", "warning"))

    errors = sum(issue["severity"] == "error" for issue in issues)
    warnings = sum(issue["severity"] == "warning" for issue in issues)
    score = max(0, 100 - errors * 15 - warnings * 5)
    status = "FAIL" if errors else ("WARN" if warnings else "PASS")
    return {
        "section": section,
        "required": section in REQUIRED_SECTIONS,
        "status": status,
        "score": score,
        "word_count": len(_words(text)),
        "issues": issues,
    }


def evaluate_report_sections(texts: Dict[str, str], data: Dict) -> Dict:
    results = []
    for section in (*REQUIRED_SECTIONS, *OPTIONAL_SECTIONS):
        if section not in texts and section in OPTIONAL_SECTIONS:
            continue
        results.append(evaluate_section(section, texts.get(section, ""), data, texts))

    required = [result for result in results if result["required"]]
    failed = [result["section"] for result in required if result["status"] == "FAIL"]
    score = round(sum(item["score"] for item in required) / max(1, len(required)), 1)
    return {
        "gate": "FAIL" if failed else "PASS",
        "score": score,
        "valuation_evaluated": False,
        "failed_required_sections": failed,
        "sections": results,
    }


def format_markdown_scorecard(report: Dict) -> str:
    lines = [
        "# Narrative Quality Gate",
        "",
        f"**Gate:** {report['gate']}  ",
        f"**Required-section score:** {report['score']}/100  ",
        "**Valuation:** Excluded and tracked separately",
        "",
        "| Section | Required | Status | Score | Words |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in report["sections"]:
        lines.append(
            f"| {item['section']} | {'Yes' if item['required'] else 'No'} | "
            f"{item['status']} | {item['score']} | {item['word_count']} |"
        )
    for item in report["sections"]:
        if not item["issues"]:
            continue
        lines.extend(["", f"## {item['section']}", ""])
        lines.extend(f"- **{issue['severity'].upper()}** — {issue['message']}" for issue in item["issues"])
    lines.append("")
    return "\n".join(lines)
