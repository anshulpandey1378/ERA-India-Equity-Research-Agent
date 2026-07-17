#!/usr/bin/env python
# coding: utf-8

import pandas as pd
import re
from typing import Dict, Optional
from openai import OpenAI

from modules.retail_sentiment_client import format_retail_sentiment_for_prompt


def _get_fallback_text(prompt_type: str, company_name: str, data: Optional[Dict] = None) -> str:
    """Returns fallback text when agent generation fails."""
    fallbacks = {
        "tagline": f"{company_name} operates as a leading player in its sector, with the investment case driven by revenue growth, margin performance, and competitive positioning. The thesis should be assessed through company-specific growth drivers, profitability trends, and valuation upside rather than generic financial strength. Investors should focus on whether earnings growth and capital allocation support the report's recommendation.",
        "company_overview": f"{company_name} operates as a prominent player in its industry sector, demonstrating consistent financial performance through strategic market positioning and operational excellence. The company has shown resilient growth patterns supported by strong demand dynamics and effective cost management strategies.",
        "investment_overview": f"{company_name} has delivered solid financial performance in recent periods, supported by strong operational execution and favorable market conditions. Revenue growth has been driven by robust demand and strategic initiatives, while margin improvements reflect operational efficiency gains.",
        "valuation_overview": f"{company_name}'s valuation should be assessed using the separately calculated valuation output, with peer multiples treated as context rather than a stand-alone fair-value conclusion. A final rating, target price, and upside assessment should only be stated after the valuation engine has completed.",
        "risks": "Key risks include: (1) Industry competition and market share pressure, (2) Regulatory changes affecting operations, (3) Economic downturns impacting demand, (4) Technology disruption risks, (5) Supply chain and operational challenges.",
        "competitor_analysis": f"{company_name}'s absolute EBITDA can be compared with the supplied peer set as an indicator of scale only. Operating efficiency, market share, and competitive superiority require comparable segment-level or margin evidence and should not be inferred from absolute EBITDA.",
        "major_takeaways": f"Revenue: Separate reported actual performance from the model's estimate period.\n\nProfitability: Interpret EBITDA-margin changes using the calculated beginning and ending margins.\n\nCost structure: Treat contribution and SG&A margins as model outputs unless supported by company disclosures.\n\nValuation: Use the valuation engine's target price, range, and method confidence before reaching an investment conclusion.",
        "news_summary": f"Recent news coverage for {company_name} reflects ongoing market interest and developments in the company's operations and strategic initiatives."
    }
    return fallbacks.get(prompt_type, f"{company_name} analysis for {prompt_type.replace('_', ' ')} section.")


# System prompts for each text section
SYSTEM_PROMPTS = {
    "tagline": "You are a sell-side equity research analyst. Create a concise 3-sentence Investment Thesis section, not a generic tagline. Sentence 1 should describe the company's core business and market position. Sentence 2 should explain company-specific growth or earnings drivers using available financial metrics. Sentence 3 should conclude with the investment view, valuation/upside context, or recommendation if available. Do not mention missing data or data limitations. Avoid generic phrases such as robust growth, well positioned, value creation, strong fundamentals, and attractive valuation unless supported by specific evidence. Use plain text, no markdown.",
    "company_overview": """You are a sell-side financial analyst. Write a 260-360 word Company Overview whose purpose is to help an investor understand how the company makes money before reading the forecasts. Cover: (1) business architecture and main operating segments, (2) products/services and primary economic drivers, (3) geographic/customer exposure when supported, and (4) a concise bridge from the latest actual revenue and EBITDA to the estimate period. Keep segment descriptions distinct from consolidated forecast numbers. Do not include peer tickers, peer EBITDA, EV/EBITDA, P/E, rating, target price, valuation conclusions, missing-data disclaimers, or statements about unavailable forecast EPS. Do not call the company dominant, a market leader, or a leading player unless quantified market-share evidence is supplied. Use plain text with short paragraphs and no markdown.""",
    "investment_overview": """You are a sell-side investment analyst. Write a 200-300 word Investment Overview that answers why earnings could change, rather than repeating the Company Overview. Organize the argument around: (1) two or three company-specific operating drivers linked to named businesses, (2) the model's revenue CAGR and EBITDA-margin direction as financial anchors, (3) one catalyst or condition that could improve the outcome, and (4) one execution dependency or risk investors should monitor. Separate observed actuals from model estimates. Absolute EBITDA may establish scale but must not imply superiority. Do not list peer multiples, narrate missing model fields, or invent valuation conclusions before valuation output exists. Use plain text with short paragraphs and no markdown.""",
    "valuation_overview": "You are a valuation analyst. Write a valuation analysis (200-300 words) covering current valuation metrics, peer comparison, and fair value assessment. Use plain text, no markdown.",
    "risks": "You are a senior equity-research risk analyst. List 5 company-specific business risks in bullet format. Prioritize industry cyclicality, regulation, competition, execution, capital allocation, leverage, technology disruption, supply chain, governance, and macro/geopolitical exposure as applicable. Do not turn model assumptions or missing model fields into investment risks. Prohibited risk themes include forecast revenue deceleration, small modeled margin changes, missing forecast EPS, modeled P/E movement, relative valuation premium by itself, or large absolute EBITDA scale. Explain the transmission mechanism from each genuine business risk to revenue, margins, cash flow, capital requirements, or valuation.",
    "competitor_analysis": "You are a competitive analyst. Write a 200-300 word competitor analysis comparing the company with the supplied peers. Start by defining what the peer set represents. If the company is diversified, explicitly state that a sector peer set covers only part of its portfolio and that consolidated multiples are not perfectly like-for-like. Compare valuation multiples and absolute EBITDA separately: absolute EBITDA indicates scale only, never efficiency, market dominance, or business quality. Explain the decision-useful implication and the limitation of the comparison. Do not discuss unavailable forecast EPS. Use plain text with short paragraphs and no markdown.",
    "major_takeaways": "You are a financial analyst. Provide 4 decision-useful takeaways covering revenue, EBITDA margin, cost-structure assumptions, and valuation/risk context. Format each with a header followed by 1-2 sentences. Do not call Contribution Margin a proxy for Gross Profit Margin; they are not interchangeable without an accounting reconciliation.",
    "news_summary": "You are a financial news analyst. Summarize the recent news (200-300 words) highlighting key developments and their investment implications. Use plain text, no markdown."
}

EVIDENCE_RULES = """
Hard evidence rules:
- A year ending in A is reported actual data. Never call it projected, forecast, expected, or estimated.
- A year ending in E is a model estimate. Clearly identify it as an estimate.
- Use only the CAGR and margin direction supplied in the Evidence Contract; do not calculate them yourself.
- Do not claim EPS growth when the Evidence Contract says forecast EPS is unavailable.
- Do not interpret forecast P/E as earnings-derived when forecast EPS is unavailable.
- Absolute EBITDA measures scale, not operating efficiency, market dominance, or competitive superiority.
- Do not claim that margin stability proves pricing power or efficiency unless separate evidence is supplied.
- Do not invent a rating, target price, fair value, or upside before valuation output is supplied.
- Distinguish factual observations from analytical interpretations and model assumptions.
"""


def _df_to_string(df: Optional[pd.DataFrame], name: str) -> str:
    """Converts a DataFrame to a markdown string for use in a prompt."""
    if df is None or df.empty:
        return f"{name}:\n[Data not available]\n"
    
    def _format_prompt_value(value):
        try:
            if value is None or pd.isna(value):
                return "-"
        except Exception:
            pass
        if isinstance(value, str):
            text = value.strip()
            if text.endswith("%") or text.lower() in {"", "nan", "none", "n/a", "na"}:
                return value
            try:
                value = float(text.replace(",", ""))
            except ValueError:
                return value
        try:
            number = float(value)
        except (TypeError, ValueError):
            return value
        absolute = abs(number)
        if absolute >= 1e12:
            return f"INR {number / 1e12:,.2f} lakh crore"
        if absolute >= 1e7:
            return f"INR {number / 1e7:,.0f} crore"
        return f"{number:,.2f}" if not number.is_integer() else f"{number:,.0f}"

    try:
        display_df = df.copy().applymap(_format_prompt_value)
        return f"{name}:\n{display_df.to_markdown(disable_numparse=True)}\n"
    except Exception as e:
        return f"{name}:\n[Error formatting data: {e}]\n"


def _to_number(value, percentage: bool = False):
    try:
        if value is None or pd.isna(value):
            return None
    except Exception:
        pass
    try:
        text = str(value).strip().replace(",", "")
        if text.lower() in {"", "nan", "none", "n/a", "na"}:
            return None
        has_percent = text.endswith("%")
        number = float(text.replace("%", ""))
        if percentage and (has_percent or abs(number) > 1):
            number /= 100
        return number
    except (TypeError, ValueError):
        return None


def _year_columns(financial_metrics: Optional[pd.DataFrame]):
    if financial_metrics is None or financial_metrics.empty:
        return [], []
    actual = [column for column in financial_metrics.columns if isinstance(column, str) and column.endswith("A")]
    estimates = [column for column in financial_metrics.columns if isinstance(column, str) and column.endswith("E")]
    key = lambda label: int(re.sub(r"\D", "", label) or 0)
    return sorted(actual, key=key), sorted(estimates, key=key)


def _metric_value(financial_metrics: pd.DataFrame, metric: str, period: str, percentage: bool = False):
    if financial_metrics is None or financial_metrics.empty or period not in financial_metrics.columns:
        return None
    row = financial_metrics[financial_metrics.get("metrics") == metric]
    if row.empty:
        return None
    return _to_number(row[period].iloc[0], percentage=percentage)


def _build_evidence_contract(data: Dict):
    financial_metrics = data.get("financial_metrics")
    actual_periods, estimate_periods = _year_columns(financial_metrics)
    facts = {
        "actual_periods": actual_periods,
        "estimate_periods": estimate_periods,
        "valuation_available": bool(data.get("valuation_data") or data.get("valuation_summary")),
        "efficiency_evidence_available": False,
    }

    lines = [
        "## Evidence Contract (authoritative; do not override)",
        f"Reported actual periods: {', '.join(actual_periods) if actual_periods else 'None'}",
        f"Model estimate periods: {', '.join(estimate_periods) if estimate_periods else 'None'}",
    ]

    if actual_periods:
        latest_actual = actual_periods[-1]
        facts["latest_actual"] = latest_actual
        lines.append(f"Latest reported actual period: {latest_actual}")

    if actual_periods and estimate_periods:
        latest_actual = actual_periods[-1]
        last_estimate = estimate_periods[-1]
        latest_revenue = _metric_value(financial_metrics, "Revenue", latest_actual)
        final_revenue = _metric_value(financial_metrics, "Revenue", last_estimate)
        year_span = int(re.sub(r"\D", "", last_estimate)) - int(re.sub(r"\D", "", latest_actual))
        forecast_cagr = None
        if latest_revenue and final_revenue and latest_revenue > 0 and year_span > 0:
            forecast_cagr = (final_revenue / latest_revenue) ** (1 / year_span) - 1
            lines.append(
                f"Revenue estimate CAGR ({latest_actual} actual base to {last_estimate} estimate): "
                f"{forecast_cagr * 100:.1f}%"
            )
        facts["forecast_cagr"] = forecast_cagr

        latest_margin = _metric_value(financial_metrics, "EBITDA Margin", latest_actual, percentage=True)
        final_margin = _metric_value(financial_metrics, "EBITDA Margin", last_estimate, percentage=True)
        if latest_margin is not None and final_margin is not None:
            change_bps = (final_margin - latest_margin) * 10000
            if change_bps > 10:
                direction = "expansion"
            elif change_bps < -10:
                direction = "compression"
            else:
                direction = "broadly stable"
            facts.update({
                "latest_ebitda_margin": latest_margin,
                "final_ebitda_margin": final_margin,
                "margin_change_bps": change_bps,
                "margin_direction": direction,
            })
            lines.append(
                f"EBITDA margin: {latest_actual} actual {latest_margin*100:.1f}% -> "
                f"{last_estimate} estimate {final_margin*100:.1f}%; direction: {direction}; "
                f"change: {change_bps:+.0f} bps"
            )

        eps_values = [_metric_value(financial_metrics, "EPS", period) for period in estimate_periods]
        eps_forecast_available = bool(eps_values) and all(value is not None for value in eps_values)
        facts["eps_forecast_available"] = eps_forecast_available
        lines.append(f"Forecast EPS available for every estimate period: {'Yes' if eps_forecast_available else 'No'}")
        if not eps_forecast_available:
            lines.append("Restriction: Do not claim forecast EPS growth or interpret estimate-period P/E as earnings-derived.")

    peer_ev_ebitda = data.get("peer_ev_ebitda")
    if peer_ev_ebitda is not None and not peer_ev_ebitda.empty:
        lines.append("Peer evidence restriction: supplied EV/EBITDA peers provide valuation context only.")
        lines.append("Peer evidence restriction: absolute EBITDA differences demonstrate scale, not efficiency or market dominance.")

    if not facts["valuation_available"]:
        lines.append("Valuation engine output supplied: No")
        lines.append("Restriction: Do not state a rating, target price, fair value, or implied upside/downside.")

    return "\n".join(lines), facts


def _validate_generated_text(text: str, prompt_type: str, facts: Dict):
    violations = []
    lowered = text.lower()
    for actual_period in facts.get("actual_periods", []):
        period = re.escape(actual_period.lower())
        bare_year = re.sub(r"\D", "", actual_period)
        if re.search(rf"(?:projected|forecast|estimated|expected)(?:\s+\w+){{0,5}}\s+{period}", lowered):
            violations.append(f"{actual_period} was described as a forecast even though it is actual")
        if re.search(rf"{period}\s+(?:is|was|were|figures?\s+were)?\s*(?:projected|forecast|estimated|expected)", lowered):
            violations.append(f"{actual_period} was described as a forecast even though it is actual")
        if bare_year and re.search(
            rf"(?:projected|forecast|estimated|expected)[^.!?]{{0,70}}\b{bare_year}\b(?![ae])",
            lowered,
        ):
            violations.append(f"Bare year {bare_year} was treated as a forecast, but the source period is {actual_period}")

    if not facts.get("eps_forecast_available", False):
        if re.search(
            r"eps\s+(?:is\s+|are\s+)?(?:expected|forecast|projected)\s+to|"
            r"(?:expected|forecast|projected)\s+eps\s+(?:growth|increase|to)",
            lowered,
        ):
            violations.append("Forecast EPS was claimed despite missing forecast EPS evidence")

    if facts.get("margin_direction") in {"compression", "broadly stable"}:
        if re.search(r"(?:expanding|expansion|improving).{0,25}ebitda margin|ebitda margin.{0,25}(?:expanding|expansion|improving)", lowered):
            violations.append("EBITDA margin expansion was claimed contrary to the calculated direction")

    if not facts.get("valuation_available", False) and prompt_type in {"tagline", "valuation_overview", "investment_overview"}:
        safe_deferral = re.search(r"only\s+be\s+stated\s+after|should\s+only\s+be\s+stated|requires?\s+the\s+valuation\s+engine", lowered)
        if not safe_deferral and re.search(r"\b(?:buy|hold|sell|outperform|underperform)\s+rating\b|target price|fair value|implied upside|implied downside", lowered):
            violations.append("A valuation conclusion was stated before valuation output was supplied")

    if prompt_type == "competitor_analysis":
        sentences = re.split(r"(?<=[.!?])\s+", lowered)
        for sentence in sentences:
            if "ebitda" in sentence and re.search(r"efficien|dominant|superior", sentence):
                violations.append("Absolute EBITDA was used to infer efficiency or dominance")
                break

    if "cagr" in lowered and facts.get("forecast_cagr") is not None:
        expected = f"{facts['forecast_cagr'] * 100:.1f}%"
        if expected not in text:
            violations.append(f"CAGR did not match the authoritative calculated value of {expected}")

    if facts.get("estimate_periods") and re.search(r"reported actual cagr|actual cagr.{0,35}(?:estimate|\d{4}e)", lowered):
        violations.append("A mixed actual-to-estimate CAGR was described as reported actual performance")

    if re.search(r"contribution margin.{0,35}(?:proxy|equivalent|same as).{0,20}gross profit margin", lowered):
        violations.append("Contribution Margin was incorrectly treated as Gross Profit Margin")

    if re.search(
        r"(?:stable|stability|maintain(?:ed|ing)?).{0,90}(?:effective control|operational efficiency|pricing power)|"
        r"(?:effective control|operational efficiency|pricing power).{0,90}(?:stable|stability)",
        lowered,
    ):
        violations.append("Margin stability was used to assert efficiency, control, or pricing power without supporting evidence")

    if not facts.get("efficiency_evidence_available", False) and re.search(
        r"operational efficiency|pricing power|effective (?:cost )?control",
        lowered,
    ):
        violations.append("Efficiency, pricing power, or cost control was asserted without supporting evidence")

    if prompt_type == "risks":
        prohibited_risk_themes = {
            "forecast revenue movement": r"revenue growth (?:deceleration|slowdown)|declining forecast revenue growth",
            "modeled margin movement": r"ebitda margin (?:compression|contraction)|modeled margin",
            "missing forecast EPS": r"absence of forecast eps|missing forecast eps|lack of eps forecast|unavailability of forecast eps",
            "relative multiple alone": r"high relative valuation|valuation premium",
            "absolute scale": r"reliance on scale|absolute ebitda.*risk",
        }
        for label, pattern in prohibited_risk_themes.items():
            if re.search(pattern, lowered):
                violations.append(f"Model output was incorrectly used as a business risk: {label}")

    if re.search(r"\b\d+(?:\.\d+)?e\+\d+\b|\b\d{10,}(?:\.\d+)?\b", lowered):
        violations.append("Financial amounts were presented as raw machine-scale numbers instead of readable INR units")

    return list(dict.fromkeys(violations))


def _prepare_user_prompt(data: Dict, prompt_type: str, company_name: str, company_ticker: str) -> str:
    """Prepare user prompt with financial data."""
    financial_metrics = data.get('financial_metrics')
    peer_ebitda = data.get('peer_ebitda')
    peer_ev_ebitda = data.get('peer_ev_ebitda')
    company_news = data.get('company_news')
    retail_sentiment = data.get('retail_sentiment')
    
    prompt = f"Company: {company_name} ({company_ticker})\n\n"
    evidence_contract, _ = _build_evidence_contract(data)
    prompt += evidence_contract + "\n\n"
    
    if financial_metrics is not None and not financial_metrics.empty:
        prompt += _df_to_string(financial_metrics, "Financial Metrics")
    
    if peer_ebitda is not None and not peer_ebitda.empty:
        prompt += _df_to_string(peer_ebitda, "Peer EBITDA Comparison")
        
    if peer_ev_ebitda is not None and not peer_ev_ebitda.empty:
        prompt += _df_to_string(peer_ev_ebitda, "Peer EV/EBITDA Comparison")
    
    if prompt_type == "news_summary" and company_news:
        prompt += f"\n## Recent News:\n"
        for i, article in enumerate(company_news[:10], 1):  # Limit to 10 articles
            prompt += f"{i}. {article.get('title', 'N/A')} ({article.get('publishedDate', 'N/A')[:10]})\n"
            prompt += f"   {article.get('text', 'N/A')[:200]}...\n\n"

    if prompt_type == "news_summary" and retail_sentiment:
        prompt += "\n" + format_retail_sentiment_for_prompt(retail_sentiment) + "\n"

    prompt += f"\nPlease provide the {prompt_type.replace('_', ' ')} based on the above data."
    return prompt


def generate_text_section(data: Dict, prompt_type: str, api_key: str, company_name: str, company_ticker: str, base_url: str = None, model: str = None) -> str:
    """
    Generates a specific text section for the equity report using OpenAI Chat API.
    
    Args:
        data: Financial data dictionary
        prompt_type: Type of text section to generate
        api_key: OpenAI API key
        company_name: Company name
        company_ticker: Stock ticker
        base_url: Optional API base URL (for proxy services like SiliconFlow)
        model: Optional model name (default: gpt-4o-mini or configured model)
    """
    
    print(f"🤖 Generating '{prompt_type}' text section...")
    
    # Validate API key
    if not api_key:
        print(f"⚠️ Warning: No API key provided. Using fallback text for '{prompt_type}'.")
        return _get_fallback_text(prompt_type, company_name, data)
    
    # Determine model to use
    default_model = "gpt-4o-mini"
    if model:
        default_model = model
    
    # Create OpenAI client
    try:
        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
            print(f"📡 Using API base URL: {base_url}")
        
        client = OpenAI(**client_kwargs)
        print(f"🤖 Using model: {default_model}")
    except Exception as e:
        print(f"⚠️ Warning: Could not create OpenAI client: {e}")
        return _get_fallback_text(prompt_type, company_name, data)
    
    # Get system prompt
    system_prompt = SYSTEM_PROMPTS.get(prompt_type, f"You are a financial analyst. Provide {prompt_type.replace('_', ' ')} analysis.") + EVIDENCE_RULES
    
    # Prepare user prompt with data
    user_prompt = _prepare_user_prompt(data, prompt_type, company_name, company_ticker)
    
    # Call OpenAI API
    try:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        response = client.chat.completions.create(
            model=default_model,
            messages=messages,
            temperature=0.2,
            max_tokens=1000
        )
        
        generated_text = response.choices[0].message.content.strip()
        
        _, facts = _build_evidence_contract(data)
        violations = _validate_generated_text(generated_text, prompt_type, facts) if generated_text else []
        if generated_text and violations:
            print(f"⚠️ Narrative integrity violations for '{prompt_type}': {violations}")
            correction = (
                "Rewrite the section and correct every violation below. Preserve useful supported content, "
                "but obey the Evidence Contract exactly.\n- " + "\n- ".join(violations)
            )
            retry_response = client.chat.completions.create(
                model=default_model,
                messages=messages + [
                    {"role": "assistant", "content": generated_text},
                    {"role": "user", "content": correction},
                ],
                temperature=0.1,
                max_tokens=1000,
            )
            generated_text = retry_response.choices[0].message.content.strip()
            violations = _validate_generated_text(generated_text, prompt_type, facts)

        if generated_text and not violations:
            print(f"✅ Successfully generated '{prompt_type}' ({len(generated_text)} chars)")
            return generated_text
        elif generated_text and violations:
            print(f"⚠️ '{prompt_type}' still failed integrity checks; using safe fallback: {violations}")
            return _get_fallback_text(prompt_type, company_name, data)
        else:
            print(f"⚠️ Warning: Empty response for '{prompt_type}'")
            return _get_fallback_text(prompt_type, company_name, data)
            
    except Exception as e:
        print(f"❌ Error generating '{prompt_type}': {e}")
        return _get_fallback_text(prompt_type, company_name, data)

# Backward compatibility - keep old function signature
def _query_openai(prompt: str, api_key: str) -> str:
    """Legacy function for backward compatibility."""
    return "Text generation now handled by agents."

if __name__ == '__main__':
    print("Testing agent-based text_generator...")
