from __future__ import annotations
import pandas as pd
from .metrics import summary_table

def default_regimes(last_date: pd.Timestamp) -> dict[str, tuple[str, str]]:
    last=pd.to_datetime(last_date).strftime("%Y-%m-%d")
    return {"COVID Crash":("2020-02-15","2020-06-30"),"Post-COVID Recovery":("2020-07-01","2021-12-31"),"2022 Bear Market":("2022-01-01","2022-12-31"),"Recent Growth Regime":("2023-01-01",last)}

def regime_analysis(returns: pd.DataFrame, rf: float = 0.03) -> pd.DataFrame:
    rows=[]
    for regime,(start,end) in default_regimes(returns.index.max()).items():
        window=returns.loc[start:end]
        if window.empty: continue
        table=summary_table(window,rf=rf).reset_index(); table.insert(0,"Regime",regime); rows.append(table)
    return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()
