"""Diagnose exact target structure, market_index residual signal, and unseen-city generalization."""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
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
    daily_mi = df.groupby("date_dt")["market_index"].transform("median")
    df["mi_clean"] = df["market_index"].fillna(daily_mi)

    clean = df[(df["rpm"] >= 1.1) & (df["rpm"] <= 4.5)].copy()
    dt = clean["date_dt"]
    doy = dt.dt.dayofyear.astype(float)
    dow = dt.dt.dayofweek.astype(float)

    # Build clean features without market_index
    w_med = float(clean["weight_clean"].median())
    X_spatial = pd.DataFrame({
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

    # 1. Check in-sample residual after pure Fourier + LGBM (on Jan-Aug -> Sep-Oct)
    tr_m = clean["date_dt"] < "2025-09-01"
    va_m = clean["date_dt"] >= "2025-09-01"

    def make_harm(dates: pd.Series, k: int = 2) -> np.ndarray:
        dy = dates.dt.dayofyear.values.astype(float)
        dw = dates.dt.dayofweek.values.astype(float)
        cols = [
            np.sin(2 * np.pi * dw / 7.0),
            np.cos(2 * np.pi * dw / 7.0),
        ]
        for h in range(1, k + 1):
            cols.append(np.sin(2 * np.pi * h * dy / 365.25))
            cols.append(np.cos(2 * np.pi * h * dy / 365.25))
        return np.column_stack(cols)

    # First check residuals on Jan-Oct using full harmonic + LGBM
    print("=== 1. HARMONIC ORDER TEST (on log(rpm), temporal split Sep-Oct) ===")
    y_log = np.log(clean["rpm"].values)
    # Fit base spatial model + harmonics in Ridge first
    for k in [1, 2, 3, 4]:
        H_tr = make_harm(clean.loc[tr_m, "date_dt"], k=k)
        H_va = make_harm(clean.loc[va_m, "date_dt"], k=k)

        m_sp = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
        m_sp.fit(X_spatial[tr_m], y_log[tr_m])
        r_tr = y_log[tr_m] - m_sp.predict(X_spatial[tr_m])
        r_va = y_log[va_m] - m_sp.predict(X_spatial[va_m])

        reg = Ridge(alpha=1.0).fit(H_tr, r_tr)
        pred_log = m_sp.predict(X_spatial[va_m]) + reg.predict(H_va)
        pred_rate = np.exp(pred_log) * clean.loc[va_m, "distance"].values
        y_va = clean.loc[va_m, "posted_rate"].values
        rmse = np.sqrt(mean_squared_error(y_va, pred_rate))
        mae = mean_absolute_error(y_va, pred_rate)
        mape = mean_absolute_percentage_error(y_va, pred_rate) * 100
        print(f"  harmonics k={k} | RMSE=${rmse:7.2f} | MAE=${mae:6.2f} | MAPE={mape:5.2f}%")

    # 2. Iterative (alternating) fit of spatial LGBM + harmonics k=2 on Sep-Oct!
    print("\n=== 2. ITERATIVE SPATIAL + HARMONIC + MI RESIDUAL TEST (Sep-Oct) ===")
    H_tr = make_harm(clean.loc[tr_m, "date_dt"], k=2)
    H_va = make_harm(clean.loc[va_m, "date_dt"], k=2)
    # Remove seasonal component iteratively
    time_pred_tr = np.zeros(tr_m.sum())
    for _ in range(3):
        m_sp = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=31,
                                 subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)
        m_sp.fit(X_spatial[tr_m], y_log[tr_m] - time_pred_tr)
        sp_tr = m_sp.predict(X_spatial[tr_m])
        reg = Ridge(alpha=1.0).fit(H_tr, y_log[tr_m] - sp_tr)
        time_pred_tr = reg.predict(H_tr)

    sp_va = m_sp.predict(X_spatial[va_m])
    time_pred_va = reg.predict(H_va)
    pred_log_va = sp_va + time_pred_va
    resid_tr = y_log[tr_m] - (sp_tr + time_pred_tr)
    resid_va = y_log[va_m] - pred_log_va
    print(f"  Iterative (k=2, no MI): RMSE=${np.sqrt(mean_squared_error(clean.loc[va_m,'posted_rate'], np.exp(pred_log_va)*clean.loc[va_m,'distance'])):.2f} "
          f"| MAE=${mean_absolute_error(clean.loc[va_m,'posted_rate'], np.exp(pred_log_va)*clean.loc[va_m,'distance']):.2f} "
          f"| MAPE={mean_absolute_percentage_error(clean.loc[va_m,'posted_rate'], np.exp(pred_log_va)*clean.loc[va_m,'distance'])*100:.2f}%")
    print(f"  log(rpm) resid std train={resid_tr.std():.5f}, val={resid_va.std():.5f}, val mean={resid_va.mean():+.5f}")

    # Check if market_index STILL explains residual on train AND val!
    mi_tr = clean.loc[tr_m, "mi_clean"].values
    mi_va = clean.loc[va_m, "mi_clean"].values
    print(f"  corr(resid_tr, mi_tr) = {np.corrcoef(resid_tr, mi_tr)[0,1]:+.4f}")
    print(f"  corr(resid_va, mi_va) = {np.corrcoef(resid_va, mi_va)[0,1]:+.4f}")
    # Check monthly mean of resid_tr and resid_va
    tmp = clean.copy()
    tmp.loc[tr_m, "resid"] = resid_tr
    tmp.loc[va_m, "resid"] = resid_va
    print("  Monthly mean log-resid (train Jan-Aug, val Sep-Oct):")
    print(tmp.groupby(tmp["date_dt"].dt.to_period("M"))["resid"].agg(["mean", "std"]).round(5).to_string())

    # 3. Check if pickup/delivery CITY IDs have signal beyond lat/lon!
    print("\n=== 3. CITY RESIDUAL SIGNAL CHECK (beyond lat/lon) ===")
    tr_tmp = tmp[tr_m]
    va_tmp = tmp[va_m]
    pu_tr = tr_tmp.groupby("pickup")["resid"].mean()
    pu_va = va_tmp.groupby("pickup")["resid"].mean()
    de_tr = tr_tmp.groupby("delivery")["resid"].mean()
    de_va = va_tmp.groupby("delivery")["resid"].mean()
    print(f"  corr(pickup mean resid train, val)   = {pu_tr.corr(pu_va):+.4f} (train std={pu_tr.std():.5f})")
    print(f"  corr(delivery mean resid train, val) = {de_tr.corr(de_va):+.4f} (train std={de_tr.std():.5f})")
    # Check exact lane residual correlation
    ln_tr = tr_tmp.groupby(["pickup", "delivery"])["resid"].mean()
    ln_va = va_tmp.groupby(["pickup", "delivery"])["resid"].mean()
    common = ln_tr.index.intersection(ln_va.index)
    print(f"  corr(lane mean resid train, val)     = {ln_tr.loc[common].corr(ln_va.loc[common]):+.4f} (n={len(common)})")


if __name__ == "__main__":
    main()
