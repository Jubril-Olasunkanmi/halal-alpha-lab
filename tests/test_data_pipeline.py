from pathlib import Path
from halal_alpha_lab.data import load_sample_prices, compute_returns, build_equal_weight_baskets

def test_sample_pipeline_runs():
    root = Path(__file__).resolve().parents[1]
    prices = load_sample_prices(root / "data" / "sample" / "sample_prices.csv")
    returns = compute_returns(prices)
    baskets = build_equal_weight_baskets(returns, ["SPUS", "HLAL", "UMMA"], ["SPY", "QQQ", "VTI"])
    assert not baskets.empty
    assert "Halal_Basket" in baskets.columns
    assert "Conventional_Basket" in baskets.columns
