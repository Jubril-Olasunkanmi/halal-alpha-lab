from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from .metrics import drawdown_series, summary_table, historical_var, conditional_var

def _save(fig,path:Path)->None:
    path.parent.mkdir(parents=True,exist_ok=True); fig.tight_layout(); fig.savefig(path,dpi=180,bbox_inches="tight"); plt.close(fig)

def growth_chart(returns:pd.DataFrame,path:Path,initial_capital:float=10000)->None:
    wealth=(1+returns.dropna()).cumprod()*initial_capital; fig,ax=plt.subplots(figsize=(11,6)); wealth.plot(ax=ax); ax.set_title("Growth of $10,000 Invested"); ax.set_ylabel("Portfolio Value"); ax.grid(True,alpha=.3); _save(fig,path)

def drawdown_chart(returns:pd.DataFrame,path:Path)->None:
    dd=returns.apply(drawdown_series); fig,ax=plt.subplots(figsize=(11,6)); dd.plot(ax=ax); ax.set_title("Drawdown Comparison"); ax.set_ylabel("Drawdown"); ax.grid(True,alpha=.3); _save(fig,path)

def risk_return_chart(returns:pd.DataFrame,path:Path,rf:float=.03)->None:
    table=summary_table(returns,rf=rf); fig,ax=plt.subplots(figsize=(10,6)); ax.scatter(table["Annualized Volatility"],table["CAGR"])
    for asset,row in table.iterrows(): ax.annotate(asset,(row["Annualized Volatility"],row["CAGR"]),fontsize=9)
    ax.set_title("Risk-Return Map"); ax.set_xlabel("Annualized Volatility"); ax.set_ylabel("CAGR"); ax.grid(True,alpha=.3); _save(fig,path)

def rolling_vol_chart(returns:pd.DataFrame,path:Path,window:int=30)->None:
    rolling=returns.rolling(window).std()*np.sqrt(252); fig,ax=plt.subplots(figsize=(11,6)); rolling.plot(ax=ax); ax.set_title(f"{window}-Day Rolling Annualized Volatility"); ax.set_ylabel("Volatility"); ax.grid(True,alpha=.3); _save(fig,path)

def rolling_sharpe_chart(returns:pd.DataFrame,path:Path,rf:float=.03,window:int=90)->None:
    rm=returns.rolling(window).mean()*252; rs=returns.rolling(window).std()*np.sqrt(252); rolling=(rm-rf)/rs; fig,ax=plt.subplots(figsize=(11,6)); rolling.plot(ax=ax); ax.set_title(f"{window}-Day Rolling Sharpe Ratio"); ax.grid(True,alpha=.3); _save(fig,path)

def correlation_heatmap(returns:pd.DataFrame,path:Path)->None:
    fig,ax=plt.subplots(figsize=(9,7)); sns.heatmap(returns.corr(),annot=True,fmt=".2f",cmap="Blues",ax=ax); ax.set_title("Return Correlation Heatmap"); _save(fig,path)

def var_cvar_chart(returns:pd.DataFrame,path:Path)->None:
    data=pd.DataFrame({"VaR 95%":returns.apply(historical_var),"CVaR 95%":returns.apply(conditional_var)}); fig,ax=plt.subplots(figsize=(9,5)); data.plot(kind="bar",ax=ax); ax.set_title("Historical VaR and CVaR"); ax.set_ylabel("Daily Return Loss Threshold"); ax.grid(True,axis="y",alpha=.3); _save(fig,path)

def weights_chart(weights:pd.Series,path:Path,title:str)->None:
    fig,ax=plt.subplots(figsize=(9,5)); weights.sort_values(ascending=False).plot(kind="bar",ax=ax); ax.set_title(title); ax.set_ylabel("Weight"); ax.grid(True,axis="y",alpha=.3); _save(fig,path)
