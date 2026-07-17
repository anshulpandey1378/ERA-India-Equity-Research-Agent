#!/usr/bin/env python
"""Shared, GDP-anchored revenue forecasting logic for reports and valuation."""

from __future__ import annotations

import math
import statistics
from typing import Dict, Mapping, Optional


def _year_number(label: str) -> Optional[int]:
    try:
        return int(str(label)[:-1])
    except (TypeError, ValueError):
        return None


def _clean_number(value) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def build_dynamic_revenue_forecast(
    revenue_by_period: Mapping[str, float],
    nominal_gdp_growth: float = 0.10,
    terminal_growth: float = 0.055,
    forecast_years: int = 3,
) -> Dict:
    """Build a conservative company-growth forecast anchored to nominal GDP.

    Historical latest growth, median growth and CAGR are blended with a GDP-linked
    company growth rate. Extreme historical changes are excluded from the blend,
    and the initial forecast is capped at 1.5x nominal GDP. Growth then fades toward
    a stage-appropriate mature rate.
    """
    actuals = []
    for period, raw_value in revenue_by_period.items():
        year = _year_number(period)
        value = _clean_number(raw_value)
        if year is not None and str(period).endswith("A") and value is not None and value > 0:
            actuals.append((year, value))
    actuals.sort(key=lambda item: item[0])

    if not actuals:
        raise ValueError("At least one positive actual revenue observation is required")

    nominal_gdp_growth = max(0.01, min(float(nominal_gdp_growth), 0.20))
    terminal_growth = max(0.0, min(float(terminal_growth), 0.08))
    forecast_years = max(1, int(forecast_years))

    raw_growth_rates = []
    for (_, previous), (_, current) in zip(actuals, actuals[1:]):
        raw_growth_rates.append((current / previous) - 1.0)
    # Exclude one-off accounting/base effects rather than silently clipping them.
    usable_growth_rates = [rate for rate in raw_growth_rates if -0.20 <= rate <= 0.30]

    latest_growth = usable_growth_rates[-1] if usable_growth_rates else None
    median_growth = statistics.median(usable_growth_rates) if usable_growth_rates else None
    if len(actuals) >= 2:
        years_elapsed = actuals[-1][0] - actuals[0][0]
        cagr = (actuals[-1][1] / actuals[0][1]) ** (1.0 / years_elapsed) - 1.0 if years_elapsed > 0 else None
        if cagr is not None and not -0.20 <= cagr <= 0.30:
            cagr = None
    else:
        cagr = None

    historical_reference_inputs = [value for value in (median_growth, cagr) if value is not None]
    historical_reference = (
        statistics.median(historical_reference_inputs)
        if historical_reference_inputs else nominal_gdp_growth
    )
    company_growth_multiplier = historical_reference / nominal_gdp_growth

    if historical_reference < 0:
        growth_stage = "Declining"
    elif company_growth_multiplier > 1.20:
        growth_stage = "Growth"
    elif company_growth_multiplier < 0.70:
        growth_stage = "Mature/Low Growth"
    else:
        growth_stage = "Mature"

    gdp_linked_growth = nominal_gdp_growth * max(0.50, min(company_growth_multiplier, 1.50))
    starting_inputs = [value for value in (latest_growth, median_growth, cagr, gdp_linked_growth) if value is not None]
    starting_growth = statistics.median(starting_inputs) if starting_inputs else gdp_linked_growth
    starting_growth = max(-0.10, min(starting_growth, nominal_gdp_growth * 1.50))

    # Slow-growth and declining businesses receive a lower terminal anchor instead
    # of being forced to grow forever at the broad-economy fallback.
    effective_terminal_growth = terminal_growth
    if growth_stage == "Declining":
        effective_terminal_growth = min(terminal_growth, 0.03)
    elif growth_stage == "Mature/Low Growth":
        effective_terminal_growth = min(terminal_growth, max(0.03, starting_growth - 0.005))

    if growth_stage == "Growth":
        mature_anchor = nominal_gdp_growth * 0.75
    elif growth_stage == "Mature":
        mature_anchor = nominal_gdp_growth * 0.65
    elif growth_stage == "Mature/Low Growth":
        mature_anchor = nominal_gdp_growth * 0.55
    else:
        mature_anchor = 0.03
    mature_growth = max(effective_terminal_growth + 0.005, min(mature_anchor, starting_growth))

    latest_actual_year = actuals[-1][0]
    growth_by_period = {}
    for index in range(forecast_years):
        progress = index / max(forecast_years - 1, 1)
        rate = starting_growth + (mature_growth - starting_growth) * progress
        growth_by_period[f"{latest_actual_year + index + 1}E"] = rate

    volatility = statistics.pstdev(usable_growth_rates) if len(usable_growth_rates) >= 2 else 0.0
    return {
        "growth_by_period": growth_by_period,
        "growth_stage": growth_stage,
        "latest_growth": latest_growth,
        "historical_median_growth": median_growth,
        "historical_cagr": cagr,
        "historical_volatility": volatility,
        "company_growth_multiplier": company_growth_multiplier,
        "gdp_linked_growth": gdp_linked_growth,
        "starting_growth": starting_growth,
        "mature_growth": mature_growth,
        "nominal_gdp_growth": nominal_gdp_growth,
        "terminal_growth": effective_terminal_growth,
        "excluded_growth_observations": len(raw_growth_rates) - len(usable_growth_rates),
        "source": "Historical revenue growth blended with nominal GDP anchor",
    }
