
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

CSV_PATH = r"data\SPY_daily.csv"


def build_features(df: pd.DataFrame):
    """
    Take a DataFrame with columns: Open, High, Low, Close, Volume
    and return feature matrix X, label y, dates, and feature names.

    Label: Direction = 1 if next day's close > today's close, else 0.
    """

    df_feat = df.copy()

    # Basic returns
    df_feat["Return"] = df_feat["Close"].pct_change()
    df_feat["LogReturn"] = np.log(df_feat["Close"]).diff()

    # Volatility: rolling standard deviation of returns
    df_feat["RollingStd_5"] = df_feat["Return"].rolling(5).std()
    df_feat["RollingStd_10"] = df_feat["Return"].rolling(10).std()

    # Trend: simple moving averages & relative price
    df_feat["SMA_5"] = df_feat["Close"].rolling(5).mean()
    df_feat["SMA_10"] = df_feat["Close"].rolling(10).mean()
    df_feat["Price_above_SMA5"] = df_feat["Close"] / df_feat["SMA_5"]

    # Momentum: 5-day rate of change
    df_feat["ROC_5"] = df_feat["Close"].pct_change(5)

    # Volume behavior
    df_feat["Volume_Change"] = df_feat["Volume"].pct_change()

    # Drop rows with NaNs from rolling windows
    df_feat = df_feat.dropna().copy()

    # Create next-day close and direction label
    df_feat["NextClose"] = df_feat["Close"].shift(-1)
    df_feat = df_feat.dropna().copy()
    df_feat["Direction"] = (df_feat["NextClose"] > df_feat["Close"]).astype(int)

    # Features vs label
    feature_cols = [c for c in df_feat.columns if c not in ["NextClose", "Direction"]]
    X = df_feat[feature_cols].values
    y = df_feat["Direction"].values
    dates = df_feat.index

    print(f"Total samples: {len(df_feat)}")
    print(f"Number of features: {len(feature_cols)}")

    return X, y, dates, feature_cols


def time_series_split(X, y, dates, train_ratio=0.7, val_ratio=0.15):
    """
    Chronological split: train, val, test.
    """
    n = len(X)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]
    dates_train, dates_val, dates_test = dates[:train_end], dates[train_end:val_end], dates[val_end:]

    print(f"Train size: {len(X_train)}, Val size: {len(X_val)}, Test size: {len(X_test)}")

    return (X_train, y_train, dates_train,
            X_val, y_val, dates_val,
            X_test, y_test, dates_test)


def load_and_prepare(csv_path: str = CSV_PATH):
    """
    Full pipeline:
    - Load CSV
    - Build features/labels
    - Time-based split
    - Scale features

    Returns:
        X_train_s, y_train,
        X_val_s, y_val,
        X_test_s, y_test,
        feature_names
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found at: {csv_path}")

    df = pd.read_csv(
        csv_path,
        skiprows=3,  # skip metadata rows: Price/Ticker/Date
        names=["Date", "Open", "High", "Low", "Close", "Volume"],
        parse_dates=["Date"],
        index_col="Date",
    )
    print(f"Loaded data with shape: {df.shape}")

    X, y, dates, feature_names = build_features(df)

    (X_train, y_train, dates_train,
     X_val, y_val, dates_val,
     X_test, y_test, dates_test) = time_series_split(X, y, dates)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    return X_train_s, y_train, X_val_s, y_val, X_test_s, y_test, feature_names
