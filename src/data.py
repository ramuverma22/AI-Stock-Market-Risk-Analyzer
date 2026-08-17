from pathlib import Path
import pandas as pd

REQUIRED = ["Date", "Open", "High", "Low", "Close", "Volume"]

def load_csv(path):
    df = pd.read_csv(path)
    df.columns = [str(c).strip().title() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing: raise ValueError(f"CSV is missing columns: {missing}")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for c in REQUIRED[1:]: df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=REQUIRED).drop_duplicates("Date").sort_values("Date").reset_index(drop=True)

def load_yahoo(ticker, period="2y"):
    import yfinance as yf
    raw = yf.download(ticker, period=period, auto_adjust=False, progress=False)
    if raw.empty: raise ValueError(f"No Yahoo Finance data returned for {ticker}.")
    if hasattr(raw.columns, "levels"): raw.columns = raw.columns.get_level_values(0)
    raw = raw.reset_index()
    raw.columns = [str(c).strip().title() for c in raw.columns]
    return raw[REQUIRED].dropna().sort_values("Date").reset_index(drop=True)

def load_data(source, ticker, period, csv_path):
    return load_yahoo(ticker, period) if source == "Yahoo Finance" else load_csv(csv_path)
