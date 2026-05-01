from __future__ import annotations
import numpy as np
import pandas as pd
TRADING_DAYS = 252

def annualized_return(r: pd.Series) -> float:
    r = r.dropna()
    if r.empty: return np.nan
    total = (1 + r).prod(); years = len(r) / TRADING_DAYS
    return total ** (1 / years) - 1 if years > 0 and total > 0 else np.nan

def annualized_volatility(r: pd.Series) -> float:
    r = r.dropna(); return r.std(ddof=1) * np.sqrt(TRADING_DAYS) if len(r) > 1 else np.nan

def downside_deviation(r: pd.Series, target: float = 0.0) -> float:
    r = r.dropna(); downside = r[r < target] - target
    return downside.std(ddof=1) * np.sqrt(TRADING_DAYS) if len(downside) > 1 else np.nan

def sharpe_ratio(r: pd.Series, rf: float = 0.03) -> float:
    vol = annualized_volatility(r)
    return (annualized_return(r) - rf) / vol if vol and not np.isnan(vol) else np.nan

def sortino_ratio(r: pd.Series, rf: float = 0.03) -> float:
    dd = downside_deviation(r)
    return (annualized_return(r) - rf) / dd if dd and not np.isnan(dd) else np.nan

def drawdown_series(r: pd.Series) -> pd.Series:
    wealth = (1 + r.dropna()).cumprod(); peak = wealth.cummax(); return wealth / peak - 1

def max_drawdown(r: pd.Series) -> float:
    dd = drawdown_series(r); return dd.min() if not dd.empty else np.nan

def calmar_ratio(r: pd.Series) -> float:
    mdd = abs(max_drawdown(r)); return annualized_return(r) / mdd if mdd and not np.isnan(mdd) else np.nan

def historical_var(r: pd.Series, level: float = 0.05) -> float:
    r = r.dropna(); return np.quantile(r, level) if not r.empty else np.nan

def conditional_var(r: pd.Series, level: float = 0.05) -> float:
    r = r.dropna(); var = historical_var(r, level); tail = r[r <= var]; return tail.mean() if not tail.empty else np.nan

def omega_ratio(r: pd.Series, threshold: float = 0.0) -> float:
    r = r.dropna(); gains = (r - threshold).clip(lower=0).sum(); losses = (threshold - r).clip(lower=0).sum()
    return gains / losses if losses != 0 else np.nan

def summary_table(returns: pd.DataFrame, rf: float = 0.03) -> pd.DataFrame:
    rows=[]
    for asset in returns.columns:
        r=returns[asset].dropna(); rows.append({"Asset":asset,"CAGR":annualized_return(r),"Annualized Volatility":annualized_volatility(r),"Sharpe Ratio":sharpe_ratio(r,rf),"Sortino Ratio":sortino_ratio(r,rf),"Max Drawdown":max_drawdown(r),"Calmar Ratio":calmar_ratio(r),"VaR 95%":historical_var(r,0.05),"CVaR 95%":conditional_var(r,0.05),"Omega Ratio":omega_ratio(r),"Skewness":r.skew(),"Kurtosis":r.kurtosis(),"Observations":len(r)})
    return pd.DataFrame(rows).set_index("Asset").sort_values("Sharpe Ratio", ascending=False)
