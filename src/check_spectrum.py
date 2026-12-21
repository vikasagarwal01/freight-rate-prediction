"""Check exact temporal spectrum (FFT + harmonic fit) of log(rpm) residual across Jan-Oct 2025."""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge


def haversine_miles(lat1, lon1, lat2, lon2):
    R = 3958.8
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def main() -> None:
    df = pd.read_csv("data/train_test.csv")
    df["date_dt"] = pd.to_datetime(df["date"])
    df["rpm"] = df["posted_rate"] / df["distance"]
    df["weight_clean"] = df["weight"].abs()
    clean = df[(df["rpm"] >= 1.1) & (df["rpm"] <= 4.5)].copy()
    w_med = float(clean["weight_clean"].median())
    X_sp = pd.DataFrame({
        "distance": clean["distance"],
        "log_distance": np.log(clean["distance"]),
        "inv_distance": 1.0 / clean["distance"],
        "weight": clean["weight_clean"].fillna(w_med),
        "is_flatbed": (clean["equipment"] == "Flatbed").astype(float),
        "is_reefer": (clean["equipment"] == "Reefer").astype(float),
        "pickup_lat": clean["pickup_lat"],
        "pickup_lon": clean["pickup_lon"],
        "delivery_lat": clean["delivery_lat"],
        "delivery_lon": clean["delivery_lon"],
        "dlat": clean["delivery_lat"] - clean["pickup_lat"],
        "dlon": clean["delivery_lon"] - clean["pickup_lon"],
        "mid_lat": 0.5 * (clean["pickup_lat"] + clean["delivery_lat"]),
        "mid_lon": 0.5 * (clean["pickup_lon"] + clean["delivery_lon"]),
        "haversine": haversine_miles(clean["pickup_lat"], clean["pickup_lon"],
                                     clean["delivery_lat"], clean["delivery_lon"]),
    })
    y_log = np.log(clean["rpm"].values)

    # Fit spatial model first with month dummies as nuisance so spatial model is clean
    m_dummies = pd.get_dummies(clean["date_dt"].dt.month, prefix="m", dtype=float)
    d_dummies = pd.get_dummies(clean["date_dt"].dt.dayofweek, prefix="d", dtype=float)
    m_sp = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
    m_sp.fit(pd.concat([X_sp, m_dummies, d_dummies], axis=1), y_log)
    # Neutralize month/day to remove seasonality
    X_sp_neutral = X_sp.copy()
    for c in list(m_dummies.columns) + list(d_dummies.columns):
        X_sp_neutral[c] = 0.0
    clean["log_time"] = y_log - m_sp.predict(pd.concat([X_sp, m_dummies, d_dummies], axis=1)) + m_sp.predict(X_sp_neutral)

    daily = clean.groupby("date_dt")["log_time"].mean().sort_index()
    daily = daily - daily.mean()
    y = daily.values
    t = daily.index.dayofyear.values.astype(float)
    dw = daily.index.dayofweek.values.astype(float)

    # Print monthly summary of daily log_time
    print("=== 1. MONTHLY MEAN OF PURE TIME EFFECT log(rpm) (centered) ===")
    print(daily.groupby(daily.index.to_period("M")).agg(["min", "mean", "max"]).round(4).to_string())

    # Fit harmonics k=1..6 + linear trend + dow
    print("\n=== 2. HARMONIC COEFFICIENTS (k=1..6) ON PURE TIME EFFECT ===")
    for with_trend in [False, True]:
        cols = [np.ones_like(t), np.sin(2*np.pi*dw/7), np.cos(2*np.pi*dw/7)]
        names = ["intercept", "dow_sin", "dow_cos"]
        if with_trend:
            cols.append((t - t.mean()) / 365.25)
            names.append("trend_yr")
        for k in range(1, 5):
            cols.append(np.sin(2 * np.pi * k * t / 365.25))
            cols.append(np.cos(2 * np.pi * k * t / 365.25))
            names += [f"sin_{k}", f"cos_{k}"]
        A = np.column_stack(cols)
        coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ coef
        r2 = 1 - np.var(resid) / np.var(y)
        print(f"\nwith_trend={with_trend} -> R^2={r2:.5f}, resid_std={resid.std():.5f}")
        for nm, cv in zip(names, coef):
            print(f"  {nm:10s}: {cv:+.5f}")

    # Check market_index correlation with resid!
    mi_d = clean.groupby("date_dt")["market_index"].mean().reindex(daily.index)
    # Use with_trend=False, k=4 residuals
    cols = [np.ones_like(t), np.sin(2*np.pi*dw/7), np.cos(2*np.pi*dw/7)]
    for k in range(1, 5):
        cols += [np.sin(2*np.pi*k*t/365.25), np.cos(2*np.pi*k*t/365.25)]
    A = np.column_stack(cols)
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    print(f"\nCorr(k=4 daily resid, daily market_index): {np.corrcoef(resid, mi_d.values)[0,1]:+.4f}")

    # Check exact top 10 residual days (holidays? spikes?)
    daily_r = pd.Series(resid, index=daily.index)
    print("\nTop 10 largest abs residual days (k=4):")
    print(daily_r.reindex(daily_r.abs().sort_values(ascending=False).index).head(10).round(5).to_string())

    # Check autocorrelation / rolling 14-day mean of residual
    print("\nBiweekly mean of k=4 residual:")
    print(daily_r.groupby((t // 15).astype(int)).mean().round(5).to_string())

    # Show implied December 2025 curve (k=4, no trend vs with trend)
    dec_days = pd.date_range("2025-12-01", "2025-12-31", freq="D")
    td = dec_days.dayofyear.values.astype(float)
    dwd = dec_days.dayofweek.values.astype(float)
    Ad = [np.ones_like(td), np.sin(2*np.pi*dwd/7), np.cos(2*np.pi*dwd/7)]
    for k in range(1, 5):
        Ad += [np.sin(2*np.pi*k*td/365.25), np.cos(2*np.pi*k*td/365.25)]
    Ad = np.column_stack(Ad)
    dec_eff = np.exp(Ad @ coef)
    print("\nImplied Dec 2025 multiplier (k=4, no trend) min/mean/max:", np.round([dec_eff.min(), dec_eff.mean(), dec_eff.max()], 4))
    print("First 10 days of Dec multiplier:", np.round(dec_eff[:10], 4))
    print("Last  10 days of Dec multiplier:", np.round(dec_eff[-10:], 4))


if __name__ == "__main__":
    main()
