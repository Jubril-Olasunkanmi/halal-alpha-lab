from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize
TRADING_DAYS=252

def portfolio_performance(weights: np.ndarray, returns: pd.DataFrame, rf: float) -> tuple[float,float,float]:
    mean_returns=returns.mean()*TRADING_DAYS; cov=returns.cov()*TRADING_DAYS
    ret=float(np.dot(weights,mean_returns)); vol=float(np.sqrt(weights.T@cov@weights)); sharpe=(ret-rf)/vol if vol>0 else np.nan
    return ret,vol,sharpe

def _optimize(returns: pd.DataFrame, objective: str, rf: float=0.03) -> pd.Series:
    clean=returns.dropna(axis=1,how="all").dropna(); n=clean.shape[1]
    if n==0: raise ValueError("No returns available for optimization.")
    bounds=tuple((0.0,1.0) for _ in range(n)); constraints=({"type":"eq","fun":lambda w: np.sum(w)-1},); initial=np.repeat(1/n,n)
    if objective=="max_sharpe": obj=lambda w: -portfolio_performance(w,clean,rf)[2]
    elif objective=="min_vol": obj=lambda w: portfolio_performance(w,clean,rf)[1]
    else: raise ValueError("objective must be 'max_sharpe' or 'min_vol'.")
    result=minimize(obj,initial,method="SLSQP",bounds=bounds,constraints=constraints)
    if not result.success: raise RuntimeError(f"Optimization failed: {result.message}")
    weights=pd.Series(result.x,index=clean.columns,name=objective); return weights.where(weights.abs()>1e-4,0.0)

def max_sharpe_weights(returns: pd.DataFrame, rf: float=0.03) -> pd.Series: return _optimize(returns,"max_sharpe",rf)
def min_vol_weights(returns: pd.DataFrame, rf: float=0.03) -> pd.Series: return _optimize(returns,"min_vol",rf)
