import pandas as pd
from halal_alpha_lab.metrics import annualized_return, annualized_volatility, summary_table

def test_summary_table_returns_expected_columns():
    returns = pd.DataFrame({"A": [0.01, -0.005, 0.002, 0.004], "B": [0.003, 0.002, -0.001, 0.001]})
    table = summary_table(returns)
    assert "Sharpe Ratio" in table.columns
    assert "Max Drawdown" in table.columns
    assert len(table) == 2

def test_metrics_do_not_crash_on_basic_series():
    r = pd.Series([0.01, -0.005, 0.002, 0.004])
    assert annualized_return(r) == annualized_return(r)
    assert annualized_volatility(r) > 0
