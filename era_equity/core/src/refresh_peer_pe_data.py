#!/usr/bin/env python
"""Refresh only the forward-P/E evidence required by the valuation engine."""

from __future__ import annotations

import argparse
import os
from datetime import datetime

import pandas as pd

from modules.market_data_api import get_fmp_ratios_and_key_metrics


def positive_number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if pd.notna(value) and value > 0 else None


def main():
    parser = argparse.ArgumentParser(
        description="Fetch same-date Yahoo forward P/E observations without regenerating report text."
    )
    parser.add_argument("--target-ticker", required=True)
    parser.add_argument("--peer-tickers", nargs="+", required=True)
    parser.add_argument("--output-file", required=True)
    args = parser.parse_args()

    target = args.target_ticker.strip().upper()
    tickers = []
    for ticker in args.peer_tickers:
        normalized = str(ticker).strip().upper()
        if normalized and normalized != target and normalized not in tickers:
            tickers.append(normalized)

    forward_pe = {}
    rejected = {}
    diagnostics = []
    for ticker in tickers:
        ratios, _ = get_fmp_ratios_and_key_metrics(ticker, api_key=None, limit=1)
        if ratios is None or ratios.empty:
            rejected[ticker] = "Yahoo ratio data unavailable"
            continue
        row = ratios.iloc[0]
        pe_value = positive_number(row.get("forwardPE"))
        diagnostics.append({
            "ticker": ticker,
            "current_price": positive_number(row.get("currentPrice")),
            "sector": row.get("sector"),
            "industry": row.get("industry"),
            "forward_eps": positive_number(row.get("forwardEPS")),
            "forward_eps_source": row.get("forwardEPSSource"),
            "calculated_forward_pe": positive_number(row.get("calculatedForwardPE")),
            "vendor_forward_pe": positive_number(row.get("vendorForwardPE")),
            "reconciliation_difference": row.get("forwardPEReconciliationDifference"),
            "status": row.get("forwardPEReconciliationStatus"),
            "rejection_reason": row.get("forwardPERejectionReason"),
        })
        if pe_value is None:
            rejected[ticker] = str(
                row.get("forwardPERejectionReason")
                or "Positive reconciled forward P/E unavailable"
            )
            continue
        if not 2.0 <= pe_value <= 80.0:
            rejected[ticker] = f"Forward P/E {pe_value:.2f}x outside 2.0x-80.0x"
            continue
        forward_pe[ticker] = pe_value

    accepted_peers = list(forward_pe)
    print(f"Accepted forward P/E peers ({len(accepted_peers)}): {accepted_peers}")
    if rejected:
        print(f"Rejected observations: {rejected}")

    if len(accepted_peers) < 3:
        raise SystemExit(
            f"P/E remains ineligible: only {len(accepted_peers)} valid peers; at least 3 required"
        )
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    output = pd.DataFrame([forward_pe], index=[datetime.now().year])
    output.index.name = "year"
    output.to_csv(args.output_file)
    diagnostics_file = os.path.splitext(args.output_file)[0] + "_diagnostics.csv"
    pd.DataFrame(diagnostics).to_csv(diagnostics_file, index=False)
    print(f"Saved forward P/E evidence: {args.output_file}")
    print(f"Saved forward P/E audit trail: {diagnostics_file}")
    print("Target EPS is model-derived by the valuation engine; Yahoo target EPS is not used")
    print("P/E evidence gate: PASS")


if __name__ == "__main__":
    main()
