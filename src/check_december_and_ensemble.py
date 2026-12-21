"""Check harmonic order, ensemble blend, and December 2025 curve shape."""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error


def haversine_miles(lat1, lon1, lat2, lon2):
    R = 3958.8
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def make_features(df: pd.DataFrame, weight_median: float, k_harm: int = 3) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    dist = df["distance"].astype(float)
    X["distance"] = dist
    X["log_distance"] = np.log(np.maximum(dist, 1.0))
    X["inv_distance"] = 1.0 / np.maximum(dist, 1.0)
    X["sqrt_distance"] = np.sqrt(np.maximum(dist, 1.0))

    w = df["weight_clean"].fillna(weight_median).astype(float)
    X["weight"] = w
    X["log_weight"] = np.log1p(w)
    X["weight_was_missing"] = df["weight_was_missing"].astype(float)

    eq = df["equipment"]
    X["is_dry_van"] = (eq == "Dry Van").astype(float)
    X["is_flatbed"] = (eq == "Flatbed").astype(float)
    X["is_reefer"] = (eq == "Reefer").astype(float)

    plat = df["pickup_lat"].astype(float)
    plon = df["pickup_lon"].astype(float)
    dlat = df["delivery_lat"].astype(float)
    dlon = df["delivery_lon"].astype(float)
    X["pickup_lat"] = plat
    X["pickup_lon"] = plon
    X["delivery_lat"] = dlat
    X["delivery_lon"] = dlon
    X["delta_lat"] = dlat - plat
    X["delta_lon"] = dlon - plon
    X["abs_delta_lat"] = X["delta_lat"].abs()
    X["abs_delta_lon"] = X["delta_lon"].abs()
    X["mid_lat"] = 0.5 * (plat + dlat)
    X["mid_lon"] = 0.5 * (plon + dlon)
    hv = haversine_miles(plat, plon, dlat, dlon)
    X["haversine"] = hv
    X["circuity"] = dist / np.maximum(hv, 1.0)
    angle = np.arctan2(X["delta_lon"], X["delta_lat"])
    X["bearing_sin"] = np.sin(angle)
    X["bearing_cos"] = np.cos(angle)

    dt = df["date_dt"]
    doy = dt.dt.dayofyear.astype(float)
    dow = dt.dt.dayofweek.astype(float)
    X["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    X["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    X["is_weekend"] = (dow >= 5).astype(float)
    for h in range(1, k_harm + 1):
        X[f"doy_sin_{h}"] = np.sin(2 * np.pi * h * doy / 365.25)
        X[f"doy_cos_{h}"] = np.cos(2 * np.pi * h * doy / 365.25)
    return X


def main() -> None:
    df = pd.read_csv("data/train_test.csv")
    df["date_dt"] = pd.to_datetime(df["date"])
    df["weight_clean"] = df["weight"].abs()
    df["weight_was_missing"] = df["weight"].isna().astype(np.float32)
    df["rpm"] = df["posted_rate"] / df["distance"]

    # Build city lat/lon lookup for december_chart_inputs
    pu_coords = df.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
    de_coords = df.groupby("delivery")[["delivery_lat", "delivery_lon"]].first()
    dec = pd.read_csv("data/december_chart_inputs.csv")
    dec["date_dt"] = pd.to_datetime(dec["date"])
    dec["weight_clean"] = dec["weight"].abs()
    dec["weight_was_missing"] = 0.0
    dec["pickup_lat"] = dec["pickup"].map(pu_coords["pickup_lat"])
    dec["pickup_lon"] = dec["pickup"].map(pu_coords["pickup_lon"])
    dec["delivery_lat"] = dec["delivery"].map(de_coords["delivery_lat"])
    dec["delivery_lon"] = dec["delivery"].map(de_coords["delivery_lon"])

    # Also print actual Lexington->Fort Wayne Dry Van Jan 2025 avg rate for sanity check!
    lfw = df[(df["pickup"] == "Lexington") & (df["delivery"] == "Fort Wayne") &
             (df["equipment"] == "Dry Van") & (df["rpm"] >= 1.1) & (df["rpm"] <= 4.5)]
    print("Actual Lexington->Fort Wayne Dry Van (360mi-normalized) by month:")
    lfw_m = lfw.copy()
    lfw_m["rate_360"] = lfw_m["rpm"] * 360.0
    print(lfw_m.groupby(lfw_m["date_dt"].dt.to_period("M"))["rate_360"].agg(["count", "mean", "min", "max"]).round(2))

    # Expanding temporal CV for Ensemble (LGBM+XGB+HGB) with k_harm = 2, 3, 4
    folds = [
        ("Fold1: Jan-Jun->Jul-Aug", "2025-07-01", "2025-09-01"),
        ("Fold2: Jan-Jul->Aug-Sep", "2025-08-01", "2025-10-01"),
        ("Fold3: Jan-Aug->Sep-Oct", "2025-09-01", "2025-11-01"),
    ]
    print("\n=== ENSEMBLE (0.45 XGB + 0.35 LGBM + 0.20 HGB) BY HARMONIC ORDER k ===")
    for k in [2, 3, 4]:
        scores = []
        for fn, s, e in folds:
            tr = df[(df["date_dt"] < s) & (df["rpm"] >= 1.1) & (df["rpm"] <= 4.5)].copy()
            va = df[(df["date_dt"] >= s) & (df["date_dt"] < e)].copy()
            vc = (va["rpm"] >= 1.1) & (va["rpm"] <= 4.5)
            wm = float(tr["weight_clean"].median())
            X_tr = make_features(tr, wm, k_harm=k)
            X_va = make_features(va, wm, k_harm=k)
            y_tr = np.log(tr["rpm"].values)

            m1 = xgb.XGBRegressor(n_estimators=700, learning_rate=0.04, max_depth=6,
                                  subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
                                  reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1,
                                  tree_method="hist", verbosity=0).fit(X_tr, y_tr)
            m2 = lgb.LGBMRegressor(n_estimators=700, learning_rate=0.04, num_leaves=31,
                                   subsample=0.8, colsample_bytree=0.8, min_child_samples=30,
                                   reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1,
                                   verbose=-1).fit(X_tr, y_tr)
            m3 = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                               min_samples_leaf=30, l2_regularization=1.0,
                                               random_state=42).fit(X_tr, y_tr)
            p_log = 0.45 * m1.predict(X_va) + 0.35 * m2.predict(X_va) + 0.20 * m3.predict(X_va)
            p_rate = np.exp(p_log) * va["distance"].values
            y_va = va["posted_rate"].values
            rmse = np.sqrt(mean_squared_error(y_va[vc], p_rate[vc]))
            mae = mean_absolute_error(y_va[vc], p_rate[vc])
            mape = mean_absolute_percentage_error(y_va[vc], p_rate[vc]) * 100
            scores.append((rmse, mae, mape))
        ms = np.mean(scores, axis=0)
        f3 = scores[2]
        print(f"  k={k} | 3-fold MEAN: RMSE=${ms[0]:6.2f} MAE=${ms[1]:5.2f} MAPE={ms[2]:4.2f}% | "
              f"Fold3(Sep-Oct): RMSE=${f3[0]:6.2f} MAE=${f3[1]:5.2f} MAPE={f3[2]:4.2f}%")

        # Also fit on full Jan-Oct and inspect Dec 2025 curve!
        tr_all = df[(df["rpm"] >= 1.1) & (df["rpm"] <= 4.5)].copy()
        wm_all = float(tr_all["weight_clean"].median())
        X_all = make_features(tr_all, wm_all, k_harm=k)
        X_dec = make_features(dec, wm_all, k_harm=k)
        y_all = np.log(tr_all["rpm"].values)
        m1 = xgb.XGBRegressor(n_estimators=700, learning_rate=0.04, max_depth=6,
                              subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
                              reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1,
                              tree_method="hist", verbosity=0).fit(X_all, y_all)
        m2 = lgb.LGBMRegressor(n_estimators=700, learning_rate=0.04, num_leaves=31,
                               subsample=0.8, colsample_bytree=0.8, min_child_samples=30,
                               reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1,
                               verbose=-1).fit(X_all, y_all)
        m3 = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           min_samples_leaf=30, l2_regularization=1.0,
                                           random_state=42).fit(X_all, y_all)
        p_dec = np.exp(0.45 * m1.predict(X_dec) + 0.35 * m2.predict(X_dec) + 0.20 * m3.predict(X_dec)) * 360.0
        print(f"       Dec 2025 L->FW (360mi DryVan 32k): min=${p_dec.min():.2f} mean=${p_dec.mean():.2f} max=${p_dec.max():.2f} "
              f"(range=${p_dec.max()-p_dec.min():.2f})")


if __name__ == "__main__":
    main()
