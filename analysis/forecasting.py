"""
UAC Program — care-load forecasting: analysis & backtest pipeline.

Cleans the raw HHS reporting data, documents the two data issues (regime shift and
recycled flow columns), runs a walk-forward backtest of baseline / statistical / ML
models on the current-regime care census, and writes the metrics used by the paper
and dashboard.

Usage:
    python analysis/forecasting.py
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "HHS_Unaccompanied_Alien_Children_Program.csv"
OUTDATA = ROOT / "data"
REGIME_START = "2025-03-01"
H = 14
HORIZONS = [1, 7, 14]


def load_clean():
    df = pd.read_csv(RAW)
    df.columns = ["date", "intake", "cbp", "transferred", "hhs", "discharged"]
    df = df.dropna(how="all")
    df = df[df["date"].notna()].copy()
    df["date"] = pd.to_datetime(df["date"], format="%B %d, %Y", errors="coerce")
    df["hhs"] = pd.to_numeric(df["hhs"].astype(str).str.replace(",", ""), errors="coerce")
    for c in ["intake", "cbp", "transferred", "discharged"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").drop_duplicates("date").reset_index(drop=True)
    return df


def report_issues(df):
    print("=== VALIDATION ===")
    print(f"clean reporting days: {len(df)} | {df['date'].min().date()} -> {df['date'].max().date()}")
    df["year"] = df["date"].dt.year
    print("\nyearly medians (regime shift):")
    print(df.groupby("year")[["intake", "hhs", "discharged"]].median().round(0).to_string())
    dup = df.duplicated(subset=["intake", "cbp", "transferred"], keep=False).mean() * 100
    print(f"\nrows with recycled (intake,cbp,transferred) triple: {dup:.0f}%")


def to_daily(df, col):
    s = df.set_index("date")[col].astype(float)
    s = s[~s.index.duplicated(keep="first")]
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D")).interpolate("time")


def feat(series):
    d = pd.DataFrame({"y": series})
    for l in [1, 7, 14]:
        d[f"lag{l}"] = d["y"].shift(l)
    d["rm7"] = d["y"].shift(1).rolling(7).mean()
    d["rm14"] = d["y"].shift(1).rolling(14).mean()
    d["rstd7"] = d["y"].shift(1).rolling(7).std()
    d["dow"] = d.index.dayofweek
    return d


def ml_recursive(train, model, h):
    hist = train.copy()
    preds = []
    for _ in range(h):
        d = feat(hist).dropna()
        model.fit(d.drop(columns="y"), d["y"])
        nxt = pd.DataFrame(index=[hist.index[-1] + pd.Timedelta(days=1)])
        nxt["lag1"] = hist.iloc[-1]
        nxt["lag7"] = hist.iloc[-7] if len(hist) >= 7 else hist.iloc[0]
        nxt["lag14"] = hist.iloc[-14] if len(hist) >= 14 else hist.iloc[0]
        nxt["rm7"] = hist.iloc[-7:].mean(); nxt["rm14"] = hist.iloc[-14:].mean()
        nxt["rstd7"] = hist.iloc[-7:].std(); nxt["dow"] = nxt.index.dayofweek
        p = model.predict(nxt[d.drop(columns="y").columns])[0]
        preds.append(p)
        hist = pd.concat([hist, pd.Series([p], index=nxt.index)])
    return np.array(preds)


def backtest(y):
    origins = list(range(len(y) - 110, len(y) - H, 7))
    rec = []
    for oi in origins:
        train = y.iloc[:oi]
        actual = y.iloc[oi:oi + H].values
        if len(train) < 40 or len(actual) < H:
            continue
        fc = {}
        fc["Naive"] = np.repeat(train.iloc[-1], H)
        fc["SeasonalNaive"] = np.array([train.iloc[-7 + (i % 7)] for i in range(H)])
        fc["MovingAvg7"] = np.repeat(train.iloc[-7:].mean(), H)
        try: fc["Holt"] = ExponentialSmoothing(train, trend="add", damped_trend=True).fit().forecast(H).values
        except Exception: fc["Holt"] = np.repeat(train.iloc[-1], H)
        try: fc["ARIMA"] = ARIMA(train, order=(1, 1, 1)).fit().forecast(H).values
        except Exception: fc["ARIMA"] = np.repeat(train.iloc[-1], H)
        try: fc["SARIMA"] = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 0, 1, 7),
                                    enforce_stationarity=False, enforce_invertibility=False).fit(disp=False).forecast(H).values
        except Exception: fc["SARIMA"] = np.repeat(train.iloc[-1], H)
        try: fc["RandomForest"] = ml_recursive(train, RandomForestRegressor(n_estimators=120, random_state=0), H)
        except Exception: fc["RandomForest"] = np.repeat(train.iloc[-1], H)
        try: fc["GradBoost"] = ml_recursive(train, GradientBoostingRegressor(n_estimators=120, random_state=0), H)
        except Exception: fc["GradBoost"] = np.repeat(train.iloc[-1], H)
        for m, pred in fc.items():
            for h in HORIZONS:
                e = pred[h - 1] - actual[h - 1]
                rec.append({"model": m, "h": h, "err": e, "ape": abs(e) / actual[h - 1] * 100})
    return pd.DataFrame(rec)


if __name__ == "__main__":
    df = load_clean()
    report_issues(df)

    hhs = to_daily(df, "hhs"); dis = to_daily(df, "discharged")
    pd.DataFrame({"hhs": hhs, "discharged": dis}).to_csv(OUTDATA / "daily_series.csv")
    df[["date", "intake", "cbp", "transferred", "hhs", "discharged"]].to_csv(OUTDATA / "observed.csv", index=False)

    y = hhs[hhs.index >= REGIME_START].asfreq("D").interpolate("time")
    print(f"\nmodeling window: {len(y)} days from {REGIME_START}")
    R = backtest(y)

    def agg(g):
        return pd.Series({"MAE": g["err"].abs().mean(),
                          "RMSE": np.sqrt((g["err"] ** 2).mean()),
                          "MAPE": g["ape"].mean()})
    tab = R.groupby(["model", "h"]).apply(agg).reset_index()
    tab.to_csv(OUTDATA / "backtest_metrics.csv", index=False)
    print("\n=== MAE by model x horizon ===")
    print(tab.pivot_table(index="model", columns="h", values="MAE").round(1).to_string())

    m = ARIMA(y, order=(1, 1, 1)).fit()
    fc = m.get_forecast(14); ci = fc.conf_int(alpha=0.05)
    print(f"\ncurrent census: {int(y.iloc[-1])}")
    print(f"14-day forecast: {int(fc.predicted_mean.iloc[-1])} "
          f"(95% {int(ci.iloc[-1,0])}-{int(ci.iloc[-1,1])})")
    print("\nwrote daily_series.csv, observed.csv, backtest_metrics.csv")
