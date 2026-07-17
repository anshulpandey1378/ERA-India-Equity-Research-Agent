#!/usr/bin/env python
# coding: utf-8
"""Shared, evidence-based operating-margin forecast logic."""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np


def _as_decimal_margin(value) -> Optional[float]:
    if value is None:
        return None
    try:
        if isinstance(value, str):
            text = value.strip().replace("%", "")
            if not text or text.lower() in {"nan", "none", "n/a", "na"}:
                return None
            number = float(text)
            return number / 100 if "%" in value or abs(number) > 1 else number
        number = float(value)
        if not np.isfinite(number):
            return None
        return number / 100 if abs(number) > 1 else number
    except (TypeError, ValueError):
        return None


def build_dynamic_margin_forecast(
    margin_history: Dict[str, object] | Iterable[object],
    growth_stage: str,
    period_labels: Optional[Sequence[str]] = None,
    forecast_periods: Optional[int] = None,
    convergence_years: int = 10,
    manual_annual_change: Optional[float] = None,
    bounds: Tuple[float, float] = (0.0, 0.80),
) -> Dict:
    """Build a gradual margin path from actual company history.

    The historical median is the normalization anchor. The latest observation
    receives a persistence weight based on the company's growth stage. By
    default, forecasts fade toward that target over the DCF horizon. A manual
    annual change remains available as an explicit override.
    """
    if isinstance(margin_history, dict):
        history_items = list(margin_history.items())
    else:
        history_items = [(str(index), value) for index, value in enumerate(margin_history)]

    clean_history = []
    for label, raw_value in history_items:
        value = _as_decimal_margin(raw_value)
        if value is not None and bounds[0] <= value <= bounds[1]:
            clean_history.append((str(label), value))

    if not clean_history:
        raise ValueError("At least one valid historical margin is required")

    def _sort_key(item):
        digits = "".join(character for character in item[0] if character.isdigit())
        return int(digits) if digits else 0

    clean_history.sort(key=_sort_key)
    values = [value for _, value in clean_history]
    latest_margin = values[-1]
    historical_median = float(np.median(values))

    persistence_by_stage = {
        "declining": 0.25,
        "growth": 0.70,
        "mature/low growth": 0.40,
        "mature": 0.55,
    }
    persistence = persistence_by_stage.get(str(growth_stage).strip().lower(), 0.55)
    normalized_target = historical_median + persistence * (latest_margin - historical_median)
    normalized_target = float(np.clip(normalized_target, bounds[0], bounds[1]))

    labels = list(period_labels or [])
    number_of_periods = forecast_periods if forecast_periods is not None else len(labels)
    number_of_periods = max(int(number_of_periods or 0), len(labels))
    if not labels:
        labels = [f"Year {year}" for year in range(1, number_of_periods + 1)]
    elif len(labels) < number_of_periods:
        labels.extend(f"Year {year}" for year in range(len(labels) + 1, number_of_periods + 1))

    margin_path = []
    source = "Historical median mean reversion with growth-stage persistence"
    for year in range(1, number_of_periods + 1):
        if manual_annual_change is not None:
            margin = latest_margin + float(manual_annual_change) * year
            source = "Explicit manual annual margin-change override"
        else:
            fade = min(year / max(int(convergence_years), 1), 1.0)
            margin = latest_margin + fade * (normalized_target - latest_margin)
        margin_path.append(float(np.clip(margin, bounds[0], bounds[1])))

    return {
        "latest_margin": latest_margin,
        "historical_median": historical_median,
        "persistence": persistence,
        "target_margin": normalized_target,
        "growth_stage": growth_stage,
        "convergence_years": int(convergence_years),
        "source": source,
        "margin_path": margin_path,
        "margin_by_period": dict(zip(labels, margin_path)),
        "historical_observations": len(values),
    }
