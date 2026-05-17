# Stock Price Direction Prediction 📈 (Work In Progress)

## Overview
This repository contains a machine learning pipeline designed to predict the next-day direction (Up or Down) of a stock's price using historical market data and technical indicators. 

**🚧 Current Status: Active Development**
This project is currently in the active experimentation phase. The existing codebase establishes our baseline data acquisition, feature engineering, and evaluation framework. We are actively iterating on the feature set and modeling approaches to improve signal-to-noise ratios in our predictions.

## Current Baseline Performance
The current models serve as our initial benchmarks. As expected with daily financial data, predicting immediate next-day movements with basic technical indicators yields high noise. 

**Model Evaluation (Current Iteration):**
* **Logistic Regression:** 
  * Accuracy: 42.34%
  * Strategy Cumulative Return: +7.86%
* **Random Forest:** 
  * Accuracy: 43.55%
  * Strategy Cumulative Return: -0.69%
* **Market Benchmark (Buy & Hold):** +35.61%

*Note: The current strategy trades on every signal without confidence thresholds, which we are addressing in the next phase.*

## Pipeline Architecture
- **Data Source:** Yahoo Finance (`yfinance`)
- **Features Engineered:**
  - Simple Moving Averages (SMA_5, SMA_20)
  - Daily Returns
  - Volatility (5-day rolling standard deviation)
  - Relative Strength Index (RSI)
- **Validation:** Strict chronological train-test splitting (80/20) to prevent data leakage and look-ahead bias.
- **Backtesting:** A custom vectorized backtesting engine to compare ML strategy returns against a buy-and-hold baseline.

## 🚀 Next Steps & Active Improvements
We are actively working on the following upgrades to improve predictive power and trading strategy robustness:

1. **Expanding the Prediction Horizon:** Shifting the target variable from a 1-day horizon to a 5-day or 10-day window to capture broader trends rather than daily noise.
2. **Advanced Feature Engineering:** Integrating broader market data (e.g., S&P 500 index movements, VIX) and macroeconomic indicators.
3. **Algorithm Upgrades:** Implementing and tuning Gradient Boosting machines (XGBoost/LightGBM) to better capture non-linear relationships in tabular data.
4. **Risk Management & Thresholds:** Moving from binary `predict()` outputs to `predict_proba()`, executing "trades" only when the model's confidence exceeds a specific threshold (e.g., > 60%).