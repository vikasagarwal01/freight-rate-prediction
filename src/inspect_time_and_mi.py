"""Inspect exact temporal, seasonal, and market_index dynamics + spatial city effects."""
from __future__ import annotations

import numpy as np
import pandas as pd


def main() -> None:
    df = pd.read_csv("data/train_test.csv")
    val = pd.read_csv("data/validation.csv")
    df["date_dt"] = pd.to_datetime(df["date"])
    val["date_dt"] = pd.to_datetime(val["date"])
    df["rpm"] = df["posted_rate"] / df["distance"]

    # Clean extreme label outliers for inspection
    clean = df[(df["rpm"] >= 1.1) & (df["rpm"] <= 4.5)].copy()

    # Daily means
    daily = clean.groupby("date_dt").agg(
        rpm=("rpm", "mean"),
        mi=("market_index", "mean"),
        dist=("distance", "mean"),
        n=("rpm", "size"),
    )
    daily_val = val.groupby("date_dt").agg(mi=("market_index", "mean"), n=("load_id", "size"))

    print("=== 1. MONTHLY AVERAGES OF RPM (adjusted approx) & MARKET_INDEX ===")
    # Fit simple additive/multiplicative baseline without time or MI to get pure time residual!
    import lightgbm as lgb
    base_cols = ["distance", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
    X_base = pd.DataFrame({
        "distance": clean["distance"],
        "weight": clean["weight"].abs().fillna(clean["weight"].abs().median()),
        "eq": clean["equipment"].map({"Dry Van": 0, "Flatbed": 1, "Reefer": 2}),
        "pickup_lat": clean["pickup_lat"],
        "pickup_lon": clean["pickup_lon"],
        "delivery_lat": clean["delivery_lat"],
        "delivery_lon": clean["delivery_lon"],
    })
    m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
    m.fit(X_base, clean["rpm"])
    clean["rpm_resid"] = clean["rpm"] - m.predict(X_base)
    clean["rpm_ratio"] = clean["rpm"] / m.predict(X_base)

    dm = clean.groupby(clean["date_dt"].dt.to_period("M")).agg(
        rpm_mean=("rpm", "mean"),
        rpm_ratio=("rpm_ratio", "mean"),
        rpm_resid=("rpm_resid", "mean"),
        mi_mean=("market_index", "mean"),
    )
    print(dm.round(4).to_string())

    print("\n=== 2. DAILY CORRELATION BETWEEN rpm_ratio AND market_index ===")
    d_full = clean.groupby("date_dt").agg(
        rpm_ratio=("rpm_ratio", "mean"),
        rpm_resid=("rpm_resid", "mean"),
        mi=("market_index", "mean"),
    )
    print("Overall corr(rpm_ratio, mi):", round(d_full["rpm_ratio"].corr(d_full["mi"]), 4))
    print("Overall corr(rpm_resid, mi):", round(d_full["rpm_resid"].corr(d_full["mi"]), 4))
    print("\nLag scan: corr(rpm_ratio[t], mi[t + lag]) for lag in [-90..+90] (top 10):")
    # Also test daily lag
    lags = list(range(-90, 91, 5)) + list(range(-14, 15))
    lags = sorted(set(lags))
    res = []
    for lag in lags:
        c = d_full["rpm_ratio"].corr(d_full["mi"].shift(lag))
        res.append((lag, c))
    res.sort(key=lambda x: abs(x[1]), reverse=True)
    for lag, c in res[:12]:
        print(f"  lag={lag:+3d} days -> corr={c:+.4f}")

    print("\n=== 3. MONTHLY CORRELATION (WITHIN-MONTH) BETWEEN rpm_ratio AND market_index ===")
    for per, g in clean.groupby(clean["date_dt"].dt.to_period("M")):
        print(f"  {per}: n={len(g):4d} | corr(ratio, mi)={g['rpm_ratio'].corr(g['market_index']):+.4f} | "
              f"mean_ratio={g['rpm_ratio'].mean():.4f} | mean_mi={g['market_index'].mean():.4f}")

    print("\n=== 4. WEEKLY (DOW) PATTERN OF rpm_ratio vs market_index ===")
    clean["dow"] = clean["date_dt"].dt.dayofweek
    dw = clean.groupby("dow").agg(
        rpm_ratio=("rpm_ratio", "mean"),
        mi=("market_index", "mean"),
    )
    print(dw.round(4).to_string())

    print("\n=== 5. VALIDATION (NOV-DEC) MONTHLY MI SUMMARY ===")
    print(daily_val.groupby(daily_val.index.to_period("M"))["mi"].agg(["min", "mean", "max"]).round(4).to_string())

    print("\n=== 6. CHECK LINEAR/NONLINEAR SEASONAL CURVE ON rpm_ratio (Jan-Oct) ===")
    d_full["doy"] = d_full.index.dayofyear.astype(float)
    # Print biweekly averages
    d_full["biweek"] = (d_full["doy"] // 15).astype(int)
    print(d_full.groupby("biweek").agg(
        start_doy=("doy", "min"),
        rpm_ratio=("rpm_ratio", "mean"),
        mi=("mi", "mean"),
    ).round(4).to_string())

    print("\n=== 7. CHECK LINEAR REGRESSION OF rpm_ratio ON (doy harmonics + dow harmonics) ===")
    t = d_full["doy"].values
    dw_v = d_full.index.dayofweek.values.astype(float)
    A = np.column_stack([
        np.ones_like(t),
        np.sin(2 * np.pi * t / 365.25),
        np.cos(2 * np.pi * t / 365.25),
        np.sin(4 * np.pi * t / 365.25),
        np.cos(4 * np.pi * t / 365.25),
        np.sin(2 * np.pi * dw_v / 7.0),
        np.cos(2 * np.pi * dw_v / 7.0),
    ])
    coef, _, _, _ = np.linalg.lstsq(A, d_full["rpm_ratio"].values, rcond=None)
    pred_harm = A @ coef
    resid = d_full["rpm_ratio"].values - pred_harm
    print("R^2 of simple harmonics on daily rpm_ratio:", round(1 - np.var(resid) / np.var(d_full["rpm_ratio"].values), 4))
    print("Resid std:", round(resid.std(), 5))
    print("Corr(resid, mi):", round(np.corrcoef(resid, d_full["mi"].values)[0, 1], 4))
    print("Coefs [1, sin1, cos1, sin2, cos2, dow_sin, dow_cos]:", np.round(coef, 5))

    # Also print harmonics fit on mi!
    coef_mi, _, _, _ = np.linalg.lstsq(A, d_full["mi"].values, rcond=None)
    pred_mi = A @ coef_mi
    resid_mi = d_full["mi"].values - pred_mi
    print("R^2 of simple harmonics on daily mi:", round(1 - np.var(resid_mi) / np.var(d_full["mi"].values), 4))
    print("Coefs mi [1, sin1, cos1, sin2, cos2, dow_sin, dow_cos]:", np.round(coef_mi, 5))

    # Check if there is a trend (linear in day) in rpm_ratio residual!
    print("Corr(resid_rpm_ratio, doy):", round(np.corrcoef(resid, t)[0, 1], 4))

    print("\n=== 8. CHECK DEC 2025 PREDICTED SEASONAL FACTOR (from Jan-Oct harmonics!) ===")
    dec_days = pd.date_range("2025-12-01", "2025-12-31", freq="D")
    td = dec_days.dayofyear.values.astype(float)
    dwd = dec_days.dayofweek.values.astype(float)
    Ad = np.column_stack([
        np.ones_like(td),
        np.sin(2 * np.pi * td / 365.25),
        np.cos(2 * np.pi * td / 365.25),
        np.sin(4 * np.pi * td / 365.25),
        np.cos(4 * np.pi * td / 365.25),
        np.sin(2 * np.pi * dwd / 7.0),
        np.cos(2 * np.pi * dwd / 7.0),
    ])
    print("Dec harmonic rpm_ratio min/mean/max:", np.round([ (Ad@coef).min(), (Ad@coef).mean(), (Ad@coef).max() ], 4))
    print("Dec harmonic mi        min/mean/max:", np.round([ (Ad@coef_mi).min(), (Ad@coef_mi).mean(), (Ad@coef_mi).max() ], 4))
    print("Actual val Dec mi      min/mean/max:", np.round([ daily_val.loc['2025-12-01':, 'mi'].min(),
                                                           daily_val.loc['2025-12-01':, 'mi'].mean(),
                                                           daily_val.loc['2025-12-01':, 'mi'].max() ], 4))


if __name__ == "__main__":
    main()
