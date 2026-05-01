from __future__ import annotations
from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd

def load_sample_prices(path: Path) -> pd.DataFrame:
    prices = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    return validate_prices(prices)

def download_prices(tickers: Iterable[str], start_date: str) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("Install yfinance or run with --sample.") from exc
    data = yf.download(list(tickers), start=start_date, auto_adjust=True, progress=False, group_by="column", threads=False)
    if data.empty:
        raise RuntimeError("No data downloaded. Yahoo Finance may be rate-limiting this request.")
    if isinstance(data.columns, pd.MultiIndex):
        if "Close" in data.columns.get_level_values(0):
            prices = data["Close"]
        elif "Adj Close" in data.columns.get_level_values(0):
            prices = data["Adj Close"]
        else:
            raise RuntimeError("Downloaded data does not contain Close or Adj Close prices.")
    else:
        prices = data.to_frame(name=list(tickers)[0]) if isinstance(data, pd.Series) else data
    return validate_prices(prices)

def validate_prices(prices: pd.DataFrame) -> pd.DataFrame:
    prices = prices.copy(); prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index().dropna(axis=1, how="all").ffill().dropna(how="all")
    if prices.empty or len(prices.columns) == 0: raise ValueError("Price table is empty after cleaning.")
    return prices

def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    returns = prices.pct_change(fill_method=None).dropna(how="all")
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna(how="all")
    if returns.empty: raise ValueError("Returns table is empty. Need at least two valid price observations.")
    return returns

def build_equal_weight_baskets(returns: pd.DataFrame, halal_assets: list[str], conventional_assets: list[str]) -> pd.DataFrame:
    halal = [x for x in halal_assets if x in returns.columns]; conv = [x for x in conventional_assets if x in returns.columns]
    if not halal: raise ValueError("No halal assets available in returns data.")
    if not conv: raise ValueError("No conventional assets available in returns data.")
    return pd.DataFrame({"Halal_Basket": returns[halal].mean(axis=1), "Conventional_Basket": returns[conv].mean(axis=1)}).dropna()
