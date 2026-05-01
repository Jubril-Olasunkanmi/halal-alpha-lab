# Halal Alpha Lab

**Halal Alpha Lab** is a GitHub-ready quantitative research project for comparing Shariah-compliant and conventional investment portfolios using risk, return, drawdown, regime analysis, CAPM, statistical testing, and portfolio optimization.

This version is intentionally lean: clean code, reproducible outputs, and credible quantitative analysis only.

## Research Question

Can Shariah-compliant portfolios compete with conventional portfolios on return, downside risk, and risk-adjusted performance?

This repository does **not** claim guaranteed profit or guaranteed outperformance. It provides a reproducible research framework for testing the evidence.

## Metrics Included

- CAGR
- Annualized volatility
- Sharpe ratio
- Sortino ratio
- Maximum drawdown
- Calmar ratio
- Historical VaR and CVaR
- Omega ratio
- Skewness and kurtosis
- CAPM alpha and beta
- Regime-level performance
- Optimized weights for max Sharpe and minimum volatility portfolios

## Quick Start on Windows CMD

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts\run_research.py --sample
```

## Run With Live Market Data

```bash
python scripts\run_research.py --live
```

## Run Tests

```bash
pytest
```

## Repository Structure

```text
halal-alpha-lab/
├── data/
├── figures/
├── reports/
├── scripts/
├── src/halal_alpha_lab/
├── tests/
├── requirements.txt
├── pyproject.toml
└── README.md
```

## GitHub Push Commands

```bash
git init
git add .
git commit -m "Initial commit - Halal Alpha Lab"
git branch -M main
git remote add origin https://github.com/YOURUSERNAME/halal-alpha-lab.git
git push -u origin main
```

## Disclaimer

This project is for research and educational purposes only. It is not financial advice. Past performance does not guarantee future returns.
