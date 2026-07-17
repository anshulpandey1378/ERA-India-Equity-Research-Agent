#!/usr/bin/env python
# coding: utf-8

from tushare import stock
import yfinance as yf
import pandas as pd
import requests
import datetime
import os

# Assuming common_utils.py is in the same parent directory (src/modules)
from .common_utils import get_api_key, load_config


def _positive_number(value):
    """Return a finite positive float, otherwise None."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if pd.notna(value) and value > 0 else None


def _extract_next_year_consensus_eps(stock):
    """Read the analyst-consensus EPS for the next fiscal year when exposed.

    yfinance has returned this table through both a method and a property over
    time, so support both shapes. The +1y row is deliberately preferred over
    the opaque ``info.forwardEps`` snapshot because its forecast horizon is
    explicit.
    """
    estimates = None
    try:
        getter = getattr(stock, "get_earnings_estimate", None)
        if callable(getter):
            estimates = getter()
        if estimates is None or not isinstance(estimates, pd.DataFrame) or estimates.empty:
            estimates = getattr(stock, "earnings_estimate", None)
    except Exception:
        estimates = None
    if not isinstance(estimates, pd.DataFrame) or estimates.empty:
        return None, None

    table = estimates.copy()
    if "period" in table.columns:
        table = table.set_index("period", drop=False)
    normalized_index = {str(index).strip().lower(): index for index in table.index}
    selected_index = normalized_index.get("+1y")
    if selected_index is None:
        return None, None
    row = table.loc[selected_index]
    for column in ("avg", "avgEstimate", "average", "consensus"):
        if column in row.index:
            value = _positive_number(row.get(column))
            if value is not None:
                return value, "Yahoo analyst-consensus EPS (+1y)"
    return None, None


def calculate_forward_pe_snapshot(info, consensus_forward_eps=None, eps_source=None):
    """Build an auditable forward-P/E observation from price and EPS.

    The ready-made vendor multiple is never used as the observation. It is
    retained only as a reconciliation check; a difference above 10% rejects
    the calculated observation as potentially stale or horizon-mismatched.
    """
    info = info or {}
    price = _positive_number(info.get("currentPrice") or info.get("regularMarketPrice"))
    forward_eps = _positive_number(consensus_forward_eps)
    source = eps_source
    if forward_eps is None:
        forward_eps = _positive_number(info.get("forwardEps"))
        source = "Yahoo info forward EPS fallback" if forward_eps is not None else None

    calculated_pe = price / forward_eps if price is not None and forward_eps is not None else None
    vendor_pe = _positive_number(info.get("forwardPE"))
    difference = (
        abs(calculated_pe - vendor_pe) / calculated_pe
        if calculated_pe is not None and vendor_pe is not None and calculated_pe > 0
        else None
    )
    status = "PASS"
    rejection_reason = None
    if calculated_pe is None:
        status = "REJECT"
        rejection_reason = "Positive same-date price and forward EPS are required"
    elif not 2.0 <= calculated_pe <= 80.0:
        status = "REJECT"
        rejection_reason = f"Calculated forward P/E {calculated_pe:.2f}x is outside 2.0x-80.0x"
    elif difference is not None and difference > 0.10:
        status = "REJECT"
        rejection_reason = (
            f"Calculated and vendor forward P/E differ by {difference:.1%}; "
            "the price/EPS horizon may be stale or mismatched"
        )

    return {
        "currentPrice": price,
        "forwardEPS": forward_eps,
        "forwardEPSSource": source,
        "calculatedForwardPE": calculated_pe,
        "vendorForwardPE": vendor_pe,
        "forwardPEReconciliationDifference": difference,
        "forwardPEReconciliationStatus": status,
        "forwardPERejectionReason": rejection_reason,
        "forwardPE": calculated_pe if status == "PASS" else None,
        "forwardPESource": "Current price / explicit forward EPS" if calculated_pe is not None else None,
    }

def fetch_yfinance_volume(ticker: str, start_date: str, end_date: str) -> pd.DataFrame | None:
    """Fetches historical trading volume data using yfinance."""
    try:
        stock_data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        if stock_data.empty:
            print(f"No data returned from yfinance for {ticker} between {start_date} and {end_date}")
            return None
        stock_data = stock_data[["Volume"]]
        stock_data.reset_index(inplace=True)
        stock_data["Date"] = pd.to_datetime(stock_data["Date"])
        return stock_data
    except Exception as e:
        print(f"Error fetching yfinance volume for {ticker}: {e}")
        return None


def fetch_fmp_enterprise_value(ticker: str, api_key: str, limit: int = 2000) -> pd.DataFrame | None:
    """Fetches historical enterprise value from Financial Modeling Prep API."""
    url = f"https://financialmodelingprep.com/api/v3/enterprise-value/{ticker}?limit={limit}&apikey={api_key}"
    try:
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        if not data:
            print(f"No EV data returned from FMP for {ticker}.")
            return None

        df = pd.DataFrame(data)
        if "date" not in df.columns or "enterpriseValue" not in df.columns:
            print(f"FMP EV data for {ticker} does not contain expected columns ('date', 'enterpriseValue'). Response: {data}")
            return None

        df["date"] = pd.to_datetime(df["date"])
        df = df[["date", "enterpriseValue"]].sort_values(by="date").reset_index(drop=True)
        return df
    except requests.exceptions.RequestException as e:
        print(f"Error fetching FMP EV for {ticker}: {e}")
        return None
    except (KeyError, ValueError) as e:
        print(f"Error processing FMP EV data for {ticker}: {e}. Response: {data if 'data' in locals() else 'N/A'}")
        return None

def get_fmp_ratios_and_key_metrics(
    ticker: str,
    api_key: str = None,
    period: str = "annual",
    limit: int = 5,
):
    """
    Replacement for FMP ratios using Yahoo Finance.
    """

    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        consensus_eps, consensus_source = _extract_next_year_consensus_eps(stock)
        forward_pe_snapshot = calculate_forward_pe_snapshot(
            info,
            consensus_forward_eps=consensus_eps,
            eps_source=consensus_source,
        )

        ratios = {
            "date": pd.Timestamp.today(),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "priceEarningsRatio": info.get("trailingPE"),
            **forward_pe_snapshot,
            "trailingEPS": info.get("trailingEps"),
            "priceToBookRatio": info.get("priceToBook"),
            "returnOnEquity": info.get("returnOnEquity"),
            "debtEquityRatio": info.get("debtToEquity"),
            "currentRatio": info.get("currentRatio"),
            "quickRatio": info.get("quickRatio"),
            "profitMargin": info.get("profitMargins"),
            "grossMargin": info.get("grossMargins"),
            "operatingMargin": info.get("operatingMargins"),
            "ebitdaMargin": info.get("ebitdaMargins"),
            "dividendYield": info.get("dividendYield"),
            "beta": info.get("beta"),
        }

        key_metrics = {
            "date": pd.Timestamp.today(),
            "marketCap": info.get("marketCap"),
            "enterpriseValue": info.get("enterpriseValue"),
            "enterpriseValueOverEBITDA": info.get("enterpriseToEbitda"),
            "revenueGrowth": info.get("revenueGrowth"),
            "earningsGrowth": info.get("earningsGrowth"),
        }

        ratios_df = pd.DataFrame([ratios])
        ratios_df["year"] = ratios_df["date"].dt.year

        key_metrics_df = pd.DataFrame([key_metrics])
        key_metrics_df["year"] = key_metrics_df["date"].dt.year

        return ratios_df, key_metrics_df

    except Exception as e:
        print(f"Error fetching Yahoo Finance ratios for {ticker}: {e}")
        return None, None

    except requests.exceptions.RequestException as e:
        print(f"Error fetching FMP ratios/key metrics for {ticker}: {e}")
    except (KeyError, ValueError) as e:
        print(f"Error processing FMP ratios/key metrics data for {ticker}: {e}")

    return ratios_df, key_metrics_df

def get_fmp_income_statement(ticker: str, api_key=None, period: str = "annual", limit: int = 5):
    try:
        stock = yf.Ticker(ticker)

        df = stock.financials.T

        if df.empty:
            return None

        df = df.reset_index()
        df.rename(columns={"index": "date"}, inplace=True)

        df["date"] = pd.to_datetime(df["date"])
        df["year"] = df["date"].dt.year

        return df.head(limit)

    except Exception as e:
        print(f"Error fetching income statement from yfinance: {e}")
        return None

def get_fmp_balance_sheet(ticker: str, api_key=None, period: str = "annual", limit: int = 5):
    try:
        stock = yf.Ticker(ticker)

        df = stock.balance_sheet.T

        if df.empty:
            return None

        df = df.reset_index()
        df.rename(columns={"index": "date"}, inplace=True)

        df["date"] = pd.to_datetime(df["date"])
        df["year"] = df["date"].dt.year

        return df.head(limit)

    except Exception as e:
        print(f"Error fetching balance sheet from yfinance: {e}")
        return None

def get_fmp_cash_flow_statement(ticker: str, api_key=None, period: str = "annual", limit: int = 5):
    try:
        stock = yf.Ticker(ticker)

        df = stock.cashflow.T

        if df.empty:
            return None

        df = df.reset_index()
        df.rename(columns={"index": "date"}, inplace=True)

        df["date"] = pd.to_datetime(df["date"])
        df["year"] = df["date"].dt.year

        return df.head(limit)

    except Exception as e:
        print(f"Error fetching cash flow from yfinance: {e}")
        return None

def get_comprehensive_financial_data(
    ticker: str,
    api_key: str = None,
    period: str = "annual",
    limit: int = 5
) -> dict:
    """
    Yahoo Finance replacement for FMP financial statements.
    Returns data in a format similar to what FinRobot expects.
    """

    print(f"Fetching comprehensive financial data for {ticker} via Yahoo Finance...")

    try:
        stock = yf.Ticker(ticker)

        income_statement = stock.financials.T
        balance_sheet = stock.balance_sheet.T
        cash_flow = stock.cashflow.T
        ratios_df, key_metrics_df = get_fmp_ratios_and_key_metrics(
    ticker,
    api_key,
    period=period,
    limit=limit
)

        # Convert index into normal columns
        for df in [income_statement, balance_sheet, cash_flow]:
            if df is not None and not df.empty:
                df.reset_index(inplace=True)

                # Rename first column to date
                first_col = df.columns[0]
                df.rename(columns={first_col: "date"}, inplace=True)

                df["date"] = pd.to_datetime(df["date"])
                df["year"] = df["date"].dt.year

        financial_data = {
            "income_statement": income_statement,
            "balance_sheet": balance_sheet,
            "cash_flow": cash_flow,
            "ratios": ratios_df,
            "key_metrics": key_metrics_df
        }

        return financial_data

    except Exception as e:
        print(f"Error fetching Yahoo Finance data for {ticker}: {e}")

        return {
            "income_statement": None,
            "balance_sheet": None,
            "cash_flow": None,
            "ratios": None,
            "key_metrics": None
        }

def combine_peer_financial_data(tickers: list[str], api_key: str, years_limit: int = 5) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Combine peer EBITDA, EV/EBITDA, and same-date forward P/E evidence."""
    all_peers_data = {}
    pe_diagnostics_records = []
    for ticker in tickers:
        income_df = get_fmp_income_statement(ticker, api_key, limit=years_limit)
        ratios_df, key_metrics_df = get_fmp_ratios_and_key_metrics(ticker, api_key, limit=years_limit)

        ticker_data = {}
        if income_df is not None and not income_df.empty:
            for _, row in income_df.iterrows():
                year = row["year"]
                if year not in ticker_data: ticker_data[year] = {}
                ticker_data[year]["EBITDA"] = (
                    row.get("EBITDA")
                    or row.get("ebitda")
                    or row.get("Normalized EBITDA")
                    )

        if key_metrics_df is not None and not key_metrics_df.empty:
            for _, row in key_metrics_df.iterrows():
                year = row["year"]
                if year not in ticker_data:
                    ticker_data[year] = {}

                ev = row.get("enterpriseValue")
                ebitda = ticker_data[year].get("EBITDA")

                # Professional fix:
                # Do not trust API's ready-made enterpriseValueOverEBITDA.
                # Calculate EV/EBITDA ourselves using EV and EBITDA from statements.
                if ev is not None and ebitda is not None and ebitda > 0:
                    ticker_data[year]["EV/EBITDA"] = ev / ebitda
                else:
                    ticker_data[year]["EV/EBITDA"] = None

        if ratios_df is not None and not ratios_df.empty:
            latest_ratio = ratios_df.iloc[0]
            year = int(latest_ratio.get("year") or pd.Timestamp.today().year)
            if year not in ticker_data:
                ticker_data[year] = {}
            forward_pe = latest_ratio.get("forwardPE")
            forward_eps = latest_ratio.get("forwardEPS")
            try:
                forward_pe = float(forward_pe)
                forward_eps = float(forward_eps)
            except (TypeError, ValueError):
                forward_pe = None
                forward_eps = None
            ticker_data[year]["Forward P/E"] = (
                forward_pe if forward_pe is not None and forward_pe > 0 else None
            )
            ticker_data[year]["Forward EPS"] = (
                forward_eps if forward_eps is not None and forward_eps > 0 else None
            )
            pe_diagnostics_records.append({
                "ticker": ticker,
                "year": year,
                "current_price": latest_ratio.get("currentPrice"),
                "sector": latest_ratio.get("sector"),
                "industry": latest_ratio.get("industry"),
                "forward_eps": latest_ratio.get("forwardEPS"),
                "forward_eps_source": latest_ratio.get("forwardEPSSource"),
                "calculated_forward_pe": latest_ratio.get("calculatedForwardPE"),
                "vendor_forward_pe": latest_ratio.get("vendorForwardPE"),
                "reconciliation_difference": latest_ratio.get("forwardPEReconciliationDifference"),
                "status": latest_ratio.get("forwardPEReconciliationStatus"),
                "rejection_reason": latest_ratio.get("forwardPERejectionReason"),
            })

        if ticker_data:
            all_peers_data[ticker] = ticker_data

    ebitda_records = []
    for ticker, yearly_data in all_peers_data.items():
        for year, metrics in yearly_data.items():
            if "EBITDA" in metrics and metrics["EBITDA"] is not None:
                ebitda_records.append({"ticker": ticker, "year": year, "EBITDA": metrics["EBITDA"]})
    df_ebitda_all = pd.DataFrame(ebitda_records)
    df_ebitda_pivot = pd.DataFrame()
    if not df_ebitda_all.empty:
        df_ebitda_pivot = df_ebitda_all.pivot(index="year", columns="ticker", values="EBITDA").sort_index()

    ev_ebitda_records = []
    for ticker, yearly_data in all_peers_data.items():
        for year, metrics in yearly_data.items():
            if "EV/EBITDA" in metrics and metrics["EV/EBITDA"] is not None:
                ev_ebitda_records.append({"ticker": ticker, "year": year, "EV/EBITDA": metrics["EV/EBITDA"]})
    df_ev_ebitda_all = pd.DataFrame(ev_ebitda_records)
    df_ev_ebitda_pivot = pd.DataFrame()
    if not df_ev_ebitda_all.empty:
        df_ev_ebitda_pivot = df_ev_ebitda_all.pivot(index="year", columns="ticker", values="EV/EBITDA").sort_index()

    pe_records = []
    for ticker, yearly_data in all_peers_data.items():
        for year, metrics in yearly_data.items():
            if metrics.get("Forward P/E") is not None:
                pe_records.append({
                    "ticker": ticker,
                    "year": year,
                    "Forward P/E": metrics["Forward P/E"],
                    "Forward EPS": metrics.get("Forward EPS"),
                })
    df_pe_pivot = pd.DataFrame()
    if pe_records:
        df_pe_all = pd.DataFrame(pe_records)
        df_pe_pivot = df_pe_all.pivot(index="year", columns="ticker", values="Forward P/E").sort_index()

    return (
        df_ebitda_pivot,
        df_ev_ebitda_pivot,
        df_pe_pivot,
        pd.DataFrame(pe_diagnostics_records),
    )

def project_ebitda_for_peers(df_ebitda_historical: pd.DataFrame, num_projection_years: int = 1) -> pd.DataFrame:
    """Projects EBITDA for future years based on average historical YoY growth."""
    df_projected = df_ebitda_historical.copy()
    if df_projected.empty:
        return df_projected

    last_historical_year = df_projected.index.max()

    for company in df_projected.columns:
        historical_values = df_projected[company].dropna()
        if len(historical_values) < 2:
            print(f"Not enough historical EBITDA data for {company} to project.")
            continue

        growth_rates = historical_values.pct_change().dropna()
        if growth_rates.empty or all(g == 0 for g in growth_rates):
            avg_growth_rate = 0
        else:
            avg_growth_rate = growth_rates.mean()

        current_ebitda = historical_values.iloc[-1]
        for i in range(1, num_projection_years + 1):
            projection_year = last_historical_year + i
            current_ebitda = current_ebitda * (1 + avg_growth_rate)
            df_projected.loc[projection_year, company] = current_ebitda

    return df_projected.sort_index()

def get_fmp_current_price(ticker: str, api_key=None):
    try:
        stock = yf.Ticker(ticker)

        info = stock.info

        if "currentPrice" in info:
            return float(info["currentPrice"])

        if "regularMarketPrice" in info:
            return float(info["regularMarketPrice"])

        return None

    except Exception as e:
        print(f"Error fetching current price from yfinance: {e}")
        return None

def get_analyst_insights(ticker: str, api_key: str = None) -> tuple[str | None, float | None]:
    """
    Fetches analyst rating and target price using FMP API.

    Args:
        ticker: Stock ticker symbol
        api_key: FMP API key (optional, will try to use existing functions if not provided)

    Returns:
        Tuple of (rating, target_price)
    """
    rating = None
    target_price = None

    try:
        # Try to get rating from FMP
        if api_key:
            rating = get_fmp_analyst_rating(ticker, api_key)
            target_price = get_fmp_target_price(ticker, api_key)

            if rating:
                print(f"[INFO] For {ticker} - Rating: {rating}")
            if target_price:
                print(f"[INFO] For {ticker} - Target Price: {target_price}")
        else:
            print(f"[WARN] No API key provided for get_analyst_insights. Skipping.")

    except Exception as e:
        print(f"[ERROR] Error in get_analyst_insights for {ticker}: {e}")

    return rating, target_price

def get_fmp_target_price(ticker: str, api_key: str) -> float | None:
    """Fetches the latest analyst target price from Financial Modeling Prep API v4."""
    url = f"https://financialmodelingprep.com/api/v4/price-target?symbol={ticker}&apikey={api_key}"
    try:
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        if data and isinstance(data, list) and len(data) > 0:
            for item in data:
                try:
                    item['parsedDate'] = pd.to_datetime(item.get('publishedDate'))
                except Exception as e:
                    print(f"Warning: Could not parse publishedDate '{item.get('publishedDate')}' for {ticker}: {e}")
                    item['parsedDate'] = None

            valid_data = [item for item in data if item['parsedDate'] is not None]

            if not valid_data:
                print(f"No valid published dates found in FMP target price data for {ticker}.")
                return None

            latest_target_info = sorted(valid_data, key=lambda x: x['parsedDate'], reverse=True)[0]

            if "priceTarget" in latest_target_info and latest_target_info["priceTarget"] is not None:
                return float(latest_target_info["priceTarget"])
            else:
                print(f"Price target not found in the latest FMP data for {ticker}. Data: {latest_target_info}")
                return None
        else:
            print(f"No target price data or unexpected format returned from FMP for {ticker}. Response: {data}")
            return None
    except requests.exceptions.RequestException as e:
        print(f"Error fetching FMP target price for {ticker}: {e}")
        return None
    except (KeyError, ValueError, TypeError) as e:
        print(f"Error processing FMP target price data for {ticker}: {e}. Response: {data if 'data' in locals() else 'N/A'}")
        return None

def get_fmp_analyst_rating(ticker: str, api_key=None) -> str | None:
    """
    Returns analyst recommendation from Yahoo Finance.
    Examples: buy, hold, sell
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        rating = info.get("recommendationKey")

        if rating:
            return rating.capitalize()

        return None

    except Exception as e:
        print(f"Error fetching analyst rating from Yahoo Finance: {e}")
        return None

def get_fmp_company_profile(ticker: str, api_key=None):
    try:
        stock = yf.Ticker(ticker)

        info = stock.info

        return {
            "companyName": info.get("longName"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "exchangeShortName": info.get("exchange"),
            "beta": info.get("beta"),
            "mktCap": info.get("marketCap"),
            "sharesOutstanding": info.get("sharesOutstanding"),
            "volAvg": info.get("averageVolume")
        }

    except Exception as e:
        print(f"Error fetching company profile from yfinance: {e}")
        return None

def get_fmp_market_cap(ticker: str, api_key=None):
    try:
        stock = yf.Ticker(ticker)

        info = stock.info

        return info.get("marketCap")

    except Exception as e:
        print(f"Error fetching market cap from yfinance: {e}")
        return None

def get_comprehensive_company_metrics(ticker: str, api_key: str | None = None) -> dict:
    """Fetch report market metadata, using Yahoo even without an FMP key."""
    print(f"Fetching comprehensive company metrics for {ticker}...")

    metrics = {
        'share_price': None,
        'target_price': None,
        'market_cap': None,
        'volume': None,
        'fwd_pe': None,
        'pb_ratio': None,
        'dividend_yield': None,
        'free_float': None,
        'roe': None,
        'net_debt_to_equity': None,
        'rating': None,
        'beta': None,
        'sector': None,
        'industry': None,
        'exchange': None,
        '52w_range': None,
        'shares_outstanding': None,
        'forward_eps': None,
        'trailing_eps': None,
        'trailing_pe': None,
    }

    # 1. Get current price and basic quote data
    current_price = get_fmp_current_price(ticker, api_key)
    if current_price:
        metrics['share_price'] = current_price

    # 2. Rating may be used as a market-reference field. ERA's report target
    # price is produced by the internal valuation engine, so an external FMP
    # consensus target is deliberately not mixed into the release workflow.
    rating = get_fmp_analyst_rating(ticker, api_key)
    if rating:
        metrics['rating'] = rating

    # 3. Get company profile data
    profile = get_fmp_company_profile(ticker, api_key)
    if profile:
        metrics['market_cap'] = profile.get('mktCap', 0) / 1e9 if profile.get('mktCap') else None  # Convert to billions
        metrics['volume'] = profile.get('volAvg', 0) / 1e6 if profile.get('volAvg') else None  # Convert to millions
        metrics['beta'] = profile.get('beta')
        metrics['sector'] = profile.get('sector', 'N/A')
        metrics['industry'] = profile.get('industry', 'N/A')
        metrics['exchange'] = profile.get('exchangeShortName', 'N/A')

    # 4. Get detailed quote data (volume, 52w range, shares outstanding)
        # 4. Get quote data from Yahoo Finance
    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        metrics["volume"] = (
            info.get("averageVolume", 0) / 1e6
            if info.get("averageVolume")
            else metrics["volume"]
        )

        low = info.get("fiftyTwoWeekLow")
        high = info.get("fiftyTwoWeekHigh")

        if low is not None and high is not None:
            metrics["52w_range"] = f"₹{low:,.0f} - ₹{high:,.0f}"

        metrics["shares_outstanding"] = info.get("sharesOutstanding")
        metrics["forward_eps"] = info.get("forwardEps")
        metrics["trailing_eps"] = info.get("trailingEps")
        metrics["trailing_pe"] = info.get("trailingPE")

    except Exception as e:
        print(f"Warning: Could not fetch Yahoo quote data: {e}")
    # 5. Get financial ratios
    try:
        ratios_df, key_metrics_df = get_fmp_ratios_and_key_metrics(ticker, api_key, limit=1)

        if ratios_df is not None and not ratios_df.empty:
            latest_ratios = ratios_df.iloc[0]
            metrics['pb_ratio'] = latest_ratios.get('priceToBookRatio')
            # Percentage fields use decimal form internally (0.091 = 9.1%).
            # Display conversion happens once in create_equity_report.py.
            metrics['roe'] = latest_ratios.get('returnOnEquity')
            metrics['net_debt_to_equity'] = latest_ratios.get('debtEquityRatio')
            # Prefer Yahoo's actual forward P/E. Only fall back to trailing P/E
            # when a forward estimate is unavailable.
            metrics['fwd_pe'] = (
                latest_ratios.get('forwardPE')
                if pd.notna(latest_ratios.get('forwardPE'))
                else latest_ratios.get('priceEarningsRatio')
            )

        if key_metrics_df is not None and not key_metrics_df.empty:
            latest_key_metrics = key_metrics_df.iloc[0]
            # Override with key metrics if available
            if latest_key_metrics.get('peRatio'):
                metrics['fwd_pe'] = latest_key_metrics['peRatio']
            if latest_key_metrics.get('pbRatio'):
                metrics['pb_ratio'] = latest_key_metrics['pbRatio']
    except Exception as e:
        print(f"Warning: Could not fetch financial ratios: {e}")

    # 6. Get dividend yield (Yahoo fallback chain)
    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        # First preference: Yahoo's direct dividend yield field.
        dividend_yield = info.get('dividendYield')

        # Second preference: derive from dividend rate.
        if dividend_yield is None:
            dividend_rate = info.get('dividendRate')
            if dividend_rate and current_price and current_price > 0:
                dividend_yield = dividend_rate / current_price

        # Third preference: derive from recent dividend history.
        if dividend_yield is None:
            try:
                dividends = stock.dividends
                if not dividends.empty and current_price and current_price > 0:
                    annual_dividend = dividends.tail(4).sum()
                    if annual_dividend > 0:
                        dividend_yield = annual_dividend / current_price
            except Exception:
                pass

        # Yahoo returns inconsistent dividend-yield units. Normalize both
        # common representations to decimal form: 0.0046 means 0.46%.
        if dividend_yield is not None:
            dividend_yield = float(dividend_yield)

            if dividend_yield < 0.1:
                normalized_dividend_yield = dividend_yield
            elif dividend_yield <= 100:
                normalized_dividend_yield = dividend_yield / 100
            elif dividend_yield > 100:
                normalized_dividend_yield = None

            metrics['dividend_yield'] = (
                round(normalized_dividend_yield, 6)
                if normalized_dividend_yield is not None
                else None
            )
        print(f"Dividend Yield Computed: {metrics['dividend_yield']}")

    except Exception as e:
        print(f"Warning: Could not compute dividend yield: {e}")

    # 7. Get shares outstanding for free float calculation (approximate)
    try:
        if profile and profile.get('sharesOutstanding'):
            # Most companies have high free float, use a reasonable estimate
            metrics['free_float'] = 0.95  # Decimal form; displayed as 95.0%.
    except Exception as e:
        print(f"Warning: Could not calculate free float: {e}")

    # Fill in any remaining None values with sensible defaults
    if metrics['free_float'] is None:
        metrics['free_float'] = 0.95
    if metrics['sector'] is None:
        metrics['sector'] = 'Unclassified'
    if metrics['rating'] is None:
        metrics['rating'] = 'N/A'

    print(f"Successfully fetched metrics for {ticker}")
    return metrics


def get_technical_indicators(ticker: str, api_key: str) -> dict:
    """从 FMP 获取历史价格并计算 SMA50/200、RSI14、MACD、成交量信号。"""
    result = {
        'sma50': None, 'sma200': None, 'rsi14': None,
        'macd': None, 'macd_signal': None, 'macd_histogram': None,
        'avg_volume_20d': None, 'latest_volume': None,
        'price': None,
        'ma_signal': 'N/A', 'rsi_signal': 'N/A',
        'macd_signal_label': 'N/A', 'volume_signal': 'N/A',
        'overall_signal': 'N/A',
    }
    try:
        import numpy as np
        url = f"https://financialmodelingprep.com/api/v3/historical-price-full/{ticker}?timeseries=250&apikey={api_key}"
        resp = requests.get(url, timeout=15)
        data = resp.json()
        prices = data.get('historical', [])
        if len(prices) < 50:
            return result

        df = pd.DataFrame(prices).sort_values('date').reset_index(drop=True)
        close = df['close'].astype(float)
        volume = df['volume'].astype(float)

        result['price'] = close.iloc[-1]

        # SMA
        sma50 = close.rolling(50).mean().iloc[-1]
        sma200 = close.rolling(200).mean().iloc[-1] if len(close) >= 200 else None
        result['sma50'] = round(sma50, 2)
        if sma200 is not None:
            result['sma200'] = round(sma200, 2)

        # MA signal
        price = close.iloc[-1]
        if sma200 is not None:
            if price > sma50 > sma200:
                result['ma_signal'] = 'Bullish'
            elif price < sma50 < sma200:
                result['ma_signal'] = 'Bearish'
            elif price > sma200:
                result['ma_signal'] = 'Neutral-Bullish'
            else:
                result['ma_signal'] = 'Neutral-Bearish'
        elif price > sma50:
            result['ma_signal'] = 'Bullish'
        else:
            result['ma_signal'] = 'Bearish'

        # RSI 14
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        rsi_val = rsi.iloc[-1]
        result['rsi14'] = round(rsi_val, 1)
        if rsi_val > 70:
            result['rsi_signal'] = 'Overbought'
        elif rsi_val < 30:
            result['rsi_signal'] = 'Oversold'
        elif rsi_val > 55:
            result['rsi_signal'] = 'Bullish'
        elif rsi_val < 45:
            result['rsi_signal'] = 'Bearish'
        else:
            result['rsi_signal'] = 'Neutral'

        # MACD (12, 26, 9)
        ema12 = close.ewm(span=12).mean()
        ema26 = close.ewm(span=26).mean()
        macd_line = ema12 - ema26
        signal_line = macd_line.ewm(span=9).mean()
        histogram = macd_line - signal_line
        result['macd'] = round(macd_line.iloc[-1], 2)
        result['macd_signal'] = round(signal_line.iloc[-1], 2)
        result['macd_histogram'] = round(histogram.iloc[-1], 2)
        if macd_line.iloc[-1] > signal_line.iloc[-1] and histogram.iloc[-1] > 0:
            result['macd_signal_label'] = 'Bullish'
        elif macd_line.iloc[-1] < signal_line.iloc[-1] and histogram.iloc[-1] < 0:
            result['macd_signal_label'] = 'Bearish'
        else:
            result['macd_signal_label'] = 'Neutral'

        # Volume
        avg_vol = volume.tail(20).mean()
        latest_vol = volume.iloc[-1]
        result['avg_volume_20d'] = round(avg_vol)
        result['latest_volume'] = round(latest_vol)
        vol_ratio = latest_vol / avg_vol if avg_vol > 0 else 1
        if vol_ratio > 1.5:
            result['volume_signal'] = 'High Activity'
        elif vol_ratio < 0.5:
            result['volume_signal'] = 'Low Activity'
        else:
            result['volume_signal'] = 'Normal'

        # Overall signal
        signals = [result['ma_signal'], result['rsi_signal'],
                   result['macd_signal_label']]
        bullish = sum(1 for s in signals if 'Bullish' in s or s == 'Oversold')
        bearish = sum(1 for s in signals if 'Bearish' in s or s == 'Overbought')
        if bullish >= 2:
            result['overall_signal'] = 'Bullish'
        elif bearish >= 2:
            result['overall_signal'] = 'Bearish'
        else:
            result['overall_signal'] = 'Neutral'

        print(f"✅ Computed technical indicators for {ticker}: {result['overall_signal']}")
    except Exception as e:
        print(f"⚠️ Could not compute technical indicators: {e}")
    return result


def get_company_news(ticker: str, api_key=None, days_back: int = 5, limit: int = 50) -> list[dict] | None:
    """
    Fetch recent company news using Yahoo Finance.
    """

    try:
        import yfinance as yf
        from datetime import datetime, timedelta

        stock = yf.Ticker(ticker)
        news = stock.news

        if not news:
            print(f"No news found for {ticker}")
            return None

        cutoff = datetime.now() - timedelta(days=days_back)

        filtered_news = []

        for article in news[:limit]:
            published = article.get("providerPublishTime")

            if published:
                published_dt = datetime.fromtimestamp(published)

                if published_dt < cutoff:
                    continue

                filtered_news.append({
                    "symbol": ticker,
                    "title": article.get("title"),
                    "publishedDate": published_dt.isoformat(),
                    "text": article.get("summary"),
                    "site": article.get("publisher"),
                    "url": article.get("link"),
                })

        print(f"Fetched {len(filtered_news)} Yahoo Finance news articles for {ticker}")

        return filtered_news

    except Exception as e:
        print(f"Error fetching Yahoo Finance news for {ticker}: {e}")
        return None


if __name__ == "__main__":
    print("Testing market_data_api.py...")
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path_test = os.path.join(current_script_dir, "..", "..", "config", "config.ini")

    fmp_api_key_for_test = "YOUR_FMP_KEY_HERE"
    if not os.path.exists(config_path_test):
        print(f"Test config file not found at {config_path_test}. Creating a dummy one for structure test.")
        os.makedirs(os.path.dirname(config_path_test), exist_ok=True)
        with open(config_path_test, "w") as f:
            f.write("[API_KEYS]\n")
            f.write("fmp_api_key = YOUR_FMP_KEY_HERE\n")
        print("Please put a valid FMP API key in the dummy config.ini to run live tests.")
    else:
        try:
            test_config = load_config(config_path_test)
            fmp_api_key_for_test = get_api_key(test_config, section="API_KEYS", key="fmp_api_key")
        except Exception as e:
            print(f"Error loading test config: {e}")

    if fmp_api_key_for_test != "YOUR_FMP_KEY_HERE" and fmp_api_key_for_test:
        print(f"\nUsing FMP API Key: {fmp_api_key_for_test[:5]}... for live FMP tests")

        print("\nTesting get_comprehensive_financial_data for AAPL...")
        financial_data = get_comprehensive_financial_data("AAPL", fmp_api_key_for_test)
        for statement_type, df in financial_data.items():
            if df is not None and not df.empty:
                print(f"{statement_type}: {len(df)} years of data")
            else:
                print(f"{statement_type}: No data")
    else:
        print("\nSkipping live FMP API tests. Please provide a valid API key in config.ini.")

    print("\nmarket_data_api.py tests complete.")
