from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

def compare_returns(x: pd.Series, y: pd.Series) -> pd.DataFrame:
    aligned = pd.concat([x,y], axis=1).dropna(); aligned.columns=["x","y"]
    if len(aligned) < 30:
        return pd.DataFrame({"Test":["Welch T-Test","Levene Variance Test","Mann-Whitney U Test"],"Statistic":[np.nan]*3,"P-Value":[np.nan]*3,"Interpretation":["Insufficient sample"]*3})
    t_stat,t_p=stats.ttest_ind(aligned["x"],aligned["y"],equal_var=False); lev_stat,lev_p=stats.levene(aligned["x"],aligned["y"]); mw_stat,mw_p=stats.mannwhitneyu(aligned["x"],aligned["y"],alternative="two-sided")
    return pd.DataFrame({"Test":["Welch T-Test","Levene Variance Test","Mann-Whitney U Test"],"Statistic":[t_stat,lev_stat,mw_stat],"P-Value":[t_p,lev_p,mw_p],"Interpretation":["Tests whether mean daily returns differ","Tests whether return variances differ","Non-parametric distribution comparison"]})

def capm_regression(asset: pd.Series, market: pd.Series, rf_daily: float = 0.03/252) -> dict[str,float]:
    aligned=pd.concat([asset,market],axis=1).dropna(); aligned.columns=["asset","market"]
    if len(aligned)<30: return {"Annual Alpha":np.nan,"Beta":np.nan,"R-Squared":np.nan,"P-Value Beta":np.nan}
    y=aligned["asset"]-rf_daily; x=aligned["market"]-rf_daily; X=sm.add_constant(x); model=sm.OLS(y,X).fit()
    return {"Annual Alpha":model.params["const"]*252,"Beta":model.params["market"],"R-Squared":model.rsquared,"P-Value Beta":model.pvalues["market"]}
