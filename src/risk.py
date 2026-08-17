import numpy as np
import pandas as pd
TRADING_DAYS = 252

def add_returns(df):
    out = df.copy(); out["Return"] = out["Close"].pct_change(); return out

def max_drawdown(close):
    peak = close.cummax(); return float((close / peak - 1).min())

def risk_metrics(df, benchmark=None, risk_free_rate=0.0):
    out = add_returns(df); r = out["Return"].dropna()
    if len(r) < 2: raise ValueError("Not enough price history.")
    daily_std = float(r.std(ddof=1)); vol = daily_std*np.sqrt(TRADING_DAYS)
    annual_return = float((1+r).prod()**(TRADING_DAYS/len(r))-1)
    rf_daily = (1+risk_free_rate)**(1/TRADING_DAYS)-1
    sharpe = float(np.sqrt(TRADING_DAYS)*(r-rf_daily).mean()/daily_std) if daily_std else 0.0
    var95 = float(np.percentile(r, 5)); mdd = max_drawdown(out["Close"])
    beta = None
    if benchmark is not None:
        b=add_returns(benchmark)[["Date","Return"]].dropna(); a=out[["Date","Return"]].dropna()
        m=a.merge(b,on="Date", suffixes=("_asset","_benchmark"))
        if len(m)>2 and m["Return_benchmark"].var(ddof=1)>0:
            beta=float(m["Return_asset"].cov(m["Return_benchmark"])/m["Return_benchmark"].var(ddof=1))
    return {"observations":int(len(r)),"annualized_volatility":vol,"annualized_return":annual_return,"max_drawdown":mdd,"historical_var_95":var95,"sharpe_ratio":sharpe,"beta":beta,"mean_daily_return":float(r.mean())}
