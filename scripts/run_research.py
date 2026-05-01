from __future__ import annotations
import argparse, sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; SRC=ROOT/"src"
if str(SRC) not in sys.path: sys.path.insert(0,str(SRC))
from halal_alpha_lab.config import ResearchConfig
from halal_alpha_lab.data import load_sample_prices, download_prices, compute_returns, build_equal_weight_baskets
from halal_alpha_lab.metrics import summary_table
from halal_alpha_lab.stats import compare_returns, capm_regression
from halal_alpha_lab.regimes import regime_analysis
from halal_alpha_lab.optimization import max_sharpe_weights, min_vol_weights
from halal_alpha_lab import plots
DATA_RAW=ROOT/"data"/"raw"; DATA_PROCESSED=ROOT/"data"/"processed"; DATA_SAMPLE=ROOT/"data"/"sample"/"sample_prices.csv"; REPORTS=ROOT/"reports"; FIGURES=ROOT/"figures"
for folder in [DATA_RAW,DATA_PROCESSED,REPORTS,FIGURES]: folder.mkdir(parents=True,exist_ok=True)

def parse_args():
    parser=argparse.ArgumentParser(description="Run Halal Alpha Lab research pipeline."); parser.add_argument("--sample",action="store_true",help="Use bundled sample data."); parser.add_argument("--live",action="store_true",help="Download live Yahoo Finance data."); parser.add_argument("--start",default=None,help="Live-data start date."); return parser.parse_args()

def get_prices(args,cfg):
    if args.live and not args.sample:
        start=args.start or cfg.start_date; print(f"Downloading live prices from Yahoo Finance starting {start}..."); prices=download_prices(cfg.all_assets,start_date=start); prices.to_csv(DATA_RAW/"live_prices.csv"); return prices
    print("Loading bundled sample prices..."); return load_sample_prices(DATA_SAMPLE)

def main():
    args=parse_args(); cfg=ResearchConfig(); prices=get_prices(args,cfg); returns=compute_returns(prices)
    available_halal=[x for x in cfg.halal_assets if x in returns.columns]; available_conventional=[x for x in cfg.conventional_assets if x in returns.columns]
    baskets=build_equal_weight_baskets(returns,available_halal,available_conventional)
    prices.to_csv(DATA_PROCESSED/"prices_used.csv"); returns.to_csv(DATA_PROCESSED/"asset_returns.csv"); baskets.to_csv(DATA_PROCESSED/"basket_returns.csv")
    print("Computing performance reports..."); summary_table(returns[available_halal+available_conventional],rf=cfg.risk_free_rate).to_csv(REPORTS/"asset_performance_summary.csv"); summary_table(baskets,rf=cfg.risk_free_rate).to_csv(REPORTS/"basket_performance_summary.csv")
    print("Running statistical tests..."); compare_returns(baskets["Halal_Basket"],baskets["Conventional_Basket"]).to_csv(REPORTS/"halal_vs_conventional_stat_tests.csv",index=False)
    print("Running CAPM regressions..."); market_name="SPY" if "SPY" in returns.columns else available_conventional[0]; market=returns[market_name]; capm_rows=[]
    for asset in available_halal+["Halal_Basket","Conventional_Basket"]:
        series=baskets[asset] if asset in baskets.columns else returns[asset]; row=capm_regression(series,market,rf_daily=cfg.risk_free_rate/252); row["Asset"]=asset; row["Market Proxy"]=market_name; capm_rows.append(row)
    pd.DataFrame(capm_rows).set_index("Asset").to_csv(REPORTS/"capm_alpha_beta.csv")
    print("Running regime analysis..."); regime_analysis(baskets,rf=cfg.risk_free_rate).to_csv(REPORTS/"regime_analysis.csv",index=False)
    print("Running portfolio optimization..."); universe=returns[available_halal+available_conventional].dropna(); maxw=max_sharpe_weights(universe,rf=cfg.risk_free_rate); minw=min_vol_weights(universe,rf=cfg.risk_free_rate); pd.DataFrame({"Max Sharpe":maxw,"Min Volatility":minw}).to_csv(REPORTS/"optimized_weights.csv")
    print("Creating figures..."); plots.growth_chart(baskets,FIGURES/"01_growth_10000.png",cfg.initial_capital); plots.drawdown_chart(baskets,FIGURES/"02_drawdown.png"); plots.risk_return_chart(universe,FIGURES/"03_risk_return_map.png",cfg.risk_free_rate); plots.rolling_vol_chart(baskets,FIGURES/"04_rolling_volatility.png"); plots.rolling_sharpe_chart(baskets,FIGURES/"05_rolling_sharpe.png",cfg.risk_free_rate); plots.correlation_heatmap(universe,FIGURES/"06_correlation_heatmap.png"); plots.var_cvar_chart(baskets,FIGURES/"07_var_cvar.png"); plots.weights_chart(maxw,FIGURES/"08_max_sharpe_weights.png","Optimized Weights - Max Sharpe"); plots.weights_chart(minw,FIGURES/"09_min_volatility_weights.png","Optimized Weights - Minimum Volatility")
    summary_text = """# Halal Alpha Lab Run Summary

Pipeline completed successfully.
"""
    (REPORTS/"run_summary.md").write_text(summary_text, encoding="utf-8")
    print("Done. Check reports/ and figures/ folders.")
if __name__=="__main__": main()
