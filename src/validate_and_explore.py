"""Validate data-splitting strategy, feature ablations, and target formulation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error


def haversine_miles(lat1, lon1, lat2, lon2):
    R = 3958.8
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def load_and_clean_base(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date_dt"] = pd.to_datetime(df["date"])
    # Fix sign-flipped negative weights
    df["weight_was_neg"] = (df["weight"] < 0).astype(np.float32)
    df["weight_was_missing"] = df["weight"].isna().astype(np.float32)
    df["weight_clean"] = df["weight"].abs()
    # Impute missing market_index using same-day median (tight daily std ~0.024)
    df["mi_was_missing"] = df["market_index"].isna().astype(np.float32)
    daily_mi = df.groupby("date_dt")["market_index"].transform("median")
    df["market_index_clean"] = df["market_index"].fillna(daily_mi)
    return df


def build_features(df: pd.DataFrame, weight_median: float, include_date: bool = True,
                   include_cities: bool = False, include_mi: bool = True,
                   include_qs: bool = False, city_map: dict | None = None) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["distance"] = df["distance"].astype(float)
    X["log_distance"] = np.log1p(X["distance"])
    X["inv_distance"] = 1.0 / np.maximum(X["distance"], 1.0)
    X["sqrt_distance"] = np.sqrt(X["distance"])

    w = df["weight_clean"].fillna(weight_median)
    X["weight"] = w
    X["weight_was_missing"] = df["weight_was_missing"]

    eq_map = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}
    X["equipment_id"] = df["equipment"].map(eq_map).astype(int)
    X["is_dry_van"] = (df["equipment"] == "Dry Van").astype(float)
    X["is_flatbed"] = (df["equipment"] == "Flatbed").astype(float)
    X["is_reefer"] = (df["equipment"] == "Reefer").astype(float)

    # Spatial features (generalize to unseen cities!)
    X["pickup_lat"] = df["pickup_lat"].astype(float)
    X["pickup_lon"] = df["pickup_lon"].astype(float)
    X["delivery_lat"] = df["delivery_lat"].astype(float)
    X["delivery_lon"] = df["delivery_lon"].astype(float)
    X["dlat"] = X["delivery_lat"] - X["pickup_lat"]
    X["dlon"] = X["delivery_lon"] - X["pickup_lon"]
    X["abs_dlat"] = X["dlat"].abs()
    X["abs_dlon"] = X["dlon"].abs()
    X["mid_lat"] = 0.5 * (X["pickup_lat"] + X["delivery_lat"])
    X["mid_lon"] = 0.5 * (X["pickup_lon"] + X["delivery_lon"])
    hv = haversine_miles(X["pickup_lat"], X["pickup_lon"], X["delivery_lat"], X["delivery_lon"])
    X["haversine"] = hv
    X["circuity"] = X["distance"] / np.maximum(hv, 1.0)
    X["bearing_sin"] = np.sin(np.arctan2(X["dlon"], X["dlat"]))
    X["bearing_cos"] = np.cos(np.arctan2(X["dlon"], X["dlat"]))

    if include_mi:
        X["market_index"] = df["market_index_clean"].astype(float)
        # Daily aggregate market_index (reduces per-row measurement noise ~0.024!)
        daily_mi_mean = df.groupby("date_dt")["market_index_clean"].transform("mean")
        X["daily_mi_mean"] = daily_mi_mean.astype(float)
        X["mi_resid"] = X["market_index"] - X["daily_mi_mean"]

    if include_date:
        dt = df["date_dt"]
        doy = dt.dt.dayofyear.astype(float)
        dow = dt.dt.dayofweek.astype(float)
        X["dow"] = dow
        X["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
        X["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
        X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        X["doy_sin2"] = np.sin(4 * np.pi * doy / 365.25)
        X["doy_cos2"] = np.cos(4 * np.pi * doy / 365.25)
        X["is_weekend"] = (dow >= 5).astype(float)
        X["day_of_month"] = dt.dt.day.astype(float)
        X["month"] = dt.dt.month.astype(float)

    if include_cities and city_map is not None:
        X["pickup_id"] = df["pickup"].map(city_map).fillna(-1).astype(int)
        X["delivery_id"] = df["delivery"].map(city_map).fillna(-1).astype(int)

    if include_qs:
        X["quote_signal"] = df["quote_signal"].astype(float)

    return X


def eval_preds(y_true, y_pred, name: str) -> dict:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    print(f"  {name:34s} | RMSE=${rmse:7.2f} | MAE=${mae:6.2f} | MAPE={mape:5.2f}%")
    return {"rmse": rmse, "mae": mae, "mape": mape}


def main() -> None:
    df = load_and_clean_base("data/train_test.csv")
    df["rpm"] = df["posted_rate"] / df["distance"]

    # Temporal validation: Train Jan-Aug (8 months), Val Sep-Oct (2 months) — mimics Nov-Dec!
    tr_mask = df["date_dt"] < "2025-09-01"
    va_mask = df["date_dt"] >= "2025-09-01"
    tr_raw = df[tr_mask].copy()
    va = df[va_mask].copy()

    # Clean extreme target outliers ONLY in training!
    # Check both clean and full validation metrics
    tr_clean = tr_raw[(tr_raw["rpm"] >= 1.1) & (tr_raw["rpm"] <= 4.5)].copy()
    va_clean_mask = (va["rpm"] >= 1.1) & (va["rpm"] <= 4.5)
    print(f"Train raw={len(tr_raw)}, clean={len(tr_clean)} (removed {len(tr_raw)-len(tr_clean)} outliers, "
          f"{(len(tr_raw)-len(tr_clean))/len(tr_raw)*100:.2f}%)")
    print(f"Val   raw={len(va)}, clean={va_clean_mask.sum()} (outliers={(~va_clean_mask).sum()}, "
          f"{(~va_clean_mask).mean()*100:.2f}%)")

    w_med = float(tr_clean["weight_clean"].median())
    all_cities = sorted(set(tr_clean["pickup"]) | set(tr_clean["delivery"]))
    city_map = {c: i for i, c in enumerate(all_cities)}

    params = dict(
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    configs = [
        ("1. Spatial+MI (no date, no qs)", dict(include_date=False, include_mi=True, include_cities=False, include_qs=False)),
        ("2. Spatial+MI+Date (no qs)", dict(include_date=True, include_mi=True, include_cities=False, include_qs=False)),
        ("3. Spatial+MI+Date+Cities (no qs)", dict(include_date=True, include_mi=True, include_cities=True, include_qs=False)),
        ("4. Spatial+Date (NO MI, NO qs)", dict(include_date=True, include_mi=False, include_cities=False, include_qs=False)),
        ("5. Spatial+MI+Date+QS (TRAP!)", dict(include_date=True, include_mi=True, include_cities=False, include_qs=True)),
    ]

    print("\n=== TARGET = RPM (rate/mile), temporal val Sep-Oct 2025 (CLEAN rows) ===")
    for label, kw in configs:
        X_tr = build_features(tr_clean, w_med, **kw)
        X_va = build_features(va, w_med, **kw)
        m = lgb.LGBMRegressor(**params)
        m.fit(X_tr, tr_clean["rpm"])
        pred_rate = np.clip(m.predict(X_va), 0.1, None) * va["distance"].values
        eval_preds(va.loc[va_clean_mask, "posted_rate"], pred_rate[va_clean_mask], label)

    print("\n=== TARGET = RPM, SAME temporal val (ALL rows incl outliers) ===")
    for label, kw in configs[:3]:
        X_tr = build_features(tr_clean, w_med, **kw)
        X_va = build_features(va, w_med, **kw)
        m = lgb.LGBMRegressor(**params)
        m.fit(X_tr, tr_clean["rpm"])
        pred_rate = np.clip(m.predict(X_va), 0.1, None) * va["distance"].values
        eval_preds(va["posted_rate"], pred_rate, label)

    print("\n=== CHECK: DOES RAW market_index vs daily_mi_mean MATTER? ===")
    # Also check target = posted_rate vs log(rpm) vs rpm
    kw_best = dict(include_date=True, include_mi=True, include_cities=False, include_qs=False)
    X_tr = build_features(tr_clean, w_med, **kw_best)
    X_va = build_features(va, w_med, **kw_best)

    # Compare targets
    m_rate = lgb.LGBMRegressor(**params)
    m_rate.fit(X_tr, tr_clean["posted_rate"])
    eval_preds(va.loc[va_clean_mask, "posted_rate"], m_rate.predict(X_va)[va_clean_mask], "Target: posted_rate (clean)")

    m_logrpm = lgb.LGBMRegressor(**params)
    m_logrpm.fit(X_tr, np.log(tr_clean["rpm"]))
    eval_preds(va.loc[va_clean_mask, "posted_rate"],
               np.exp(m_logrpm.predict(X_va)[va_clean_mask]) * va.loc[va_clean_mask, "distance"].values,
               "Target: log(rpm) (clean)")

    # Print feature importances for RPM model
    m_rpm = lgb.LGBMRegressor(**params)
    m_rpm.fit(X_tr, tr_clean["rpm"])
    imp = pd.Series(m_rpm.feature_importances_, index=X_tr.columns).sort_values(ascending=False)
    print("\n=== TOP 15 FEATURES (RPM model, gain/split count) ===")
    print(imp.head(15).to_string())

    # Check residuals by month & equipment & region to see what we missed!
    pred_tr_va = m_rpm.predict(X_va)
    va = va.copy()
    va["pred_rpm"] = pred_tr_va
    va["err_rpm"] = va["rpm"] - va["pred_rpm"]
    va_c = va[va_clean_mask]
    print("\n=== RESIDUAL CHECK ON SEP-OCT (CLEAN) ===")
    print("Mean error by month:", va_c.groupby(va_c["date_dt"].dt.to_period("M"))["err_rpm"].mean().round(4).to_dict())
    print("Mean error by equipment:", va_c.groupby("equipment")["err_rpm"].mean().round(4).to_dict())
    print("Mean error by dow:", va_c.groupby(va_c["date_dt"].dt.dayofweek)["err_rpm"].mean().round(4).to_dict())
    print("Top 5 worst pickup cities (by abs mean err_rpm):")
    ce = va_c.groupby("pickup")["err_rpm"].agg(["count", "mean", "std"])
    print(ce.reindex(ce["mean"].abs().sort_values(ascending=False).index).head(8).round(4))
    print("Top 5 worst delivery cities (by abs mean err_rpm):")
    de = va_c.groupby("delivery")["err_rpm"].agg(["count", "mean", "std"])
    print(de.reindex(de["mean"].abs().sort_values(ascending=False).index).head(8).round(4))


if __name__ == "__main__":
    main()
