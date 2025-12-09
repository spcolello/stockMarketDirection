import yfinance as yf
import pandas as pd

df = yf.download("SPY", start="2010-01-01", end="2025-01-01")

df = df[['Open', 'High', 'Low', 'Close', 'Volume']]

df.to_csv("data/SPY_daily.csv")
