import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. DATA ACQUISITION
# ==========================================
# We'll use Apple (AAPL) stock data for this example
ticker = "AAPL"
print(f"Downloading data for {ticker}...")
data = yf.download(ticker, start="2020-01-01", end="2025-01-01")

# Clean multi-index columns if present (common in recent yfinance versions)
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

# ==========================================
# 2. FEATURE ENGINEERING (Technical Indicators)
# ==========================================
df = data[["Open", "High", "Low", "Close", "Volume"]].copy()

# Simple Moving Averages (SMA)
df["SMA_5"] = df["Close"].rolling(window=5).mean()
df["SMA_20"] = df["Close"].rolling(window=20).mean()

# Daily Returns & Volatility
df["Return"] = df["Close"].pct_change()
df["Volatility_5"] = df["Return"].rolling(window=5).std()

# Relative Strength Index (RSI) - Simple implementation
delta = df["Close"].diff()
gain = delta.where(delta > 0, 0).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
rs = gain / loss
df["RSI"] = 100 - (100 / (1 + rs))

# ==========================================
# 3. DEFINE TARGET VARIABLE
# ==========================================
# Target: 1 if next day's Close is higher than today's Close, else 0
df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

# Drop rows with NaN values created by indicators and shifting
df.dropna(inplace=True)

# Define Features (X) and Target (y)
feature_cols = ["SMA_5", "SMA_20", "Return", "Volatility_5", "RSI", "Volume"]
X = df[feature_cols]
y = df["Target"]

# ==========================================
# 4. TRAIN-TEST SPLIT (Time-Series Safe)
# ==========================================
# For stock data, always split chronologically (no random shuffles!)
split_idx = int(len(df) * 0.8)

X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

# Scale features (crucial for Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 5. MODEL TRAINING & EVALUATION
# ==========================================
models = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=5, random_state=42
    ),
}

preds = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    preds[name] = y_pred

    print(f"\n{"="*10} {name} Evaluation {"="*10}")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
    print(classification_report(y_test, y_pred))

# ==========================================
# 6. SIMPLE BACKTESTING
# ==========================================
print(f"\n{"="*10} Backtesting Performance {"="*10}")

# Get the actual market returns for the test period
# (We look at the next-day returns because our prediction is for the next day)
test_returns = df["Return"].iloc[split_idx:].shift(-1).dropna()

# Align predictions with the test returns index
for name, y_pred in preds.items():
    # Truncate the last prediction because we don't have tomorrow's return to backtest against
    strategy_signals = y_pred[:-1]

    # Convert 0 (No trade/Short) to -1 if you want to short, or keep 0 for cash. Let's use 0 for cash.
    # Strategy Return = Signal * Next Day's Market Return
    strategy_returns = strategy_signals * test_returns

    cum_market_return = (1 + test_returns).prod() - 1
    cum_strategy_return = (1 + strategy_returns).prod() - 1

    print(f"{name} Strategy Cumulative Return: {cum_strategy_return:.2%}")

print(f"Buy & Hold (Market) Cumulative Return: {cum_market_return:.2%}")