"""Benchmark candidate models using expanding temporal CV and leave-city-out CV."""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def haversine_miles(lat1, lon1, lat2, lon2):
    R = 3958.8
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date_dt"] = pd.to_datetime(out["date"])
    out["weight_clean"] = out["weight"].abs()
    out["weight_was_missing"] = out["weight"].isna().astype(np.float32)
    out["weight_was_neg"] = (out["weight"] < 0).astype(np.float32)
    # Daily median imputation for missing market_index
    if "market_index" in out.columns:
        daily_mi = out.groupby("date_dt")["market_index"].transform("median")
        out["mi_clean"] = out["market_index"].fillna(daily_mi)
    else:
        out["mi_clean"] = np.nan
    return out


def make_features(
    df: pd.DataFrame,
    weight_median: float,
    include_time: bool = True,
    k_harm: int = 4,
    include_mi: bool = False,
    include_qs: bool = False,
) -> pd.DataFrame:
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

    # Spatial features (generalize to unseen cities!)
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

    if include_time:
        dt = df["date_dt"]
        doy = dt.dt.dayofyear.astype(float)
        dow = dt.dt.dayofweek.astype(float)
        X["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
        X["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
        X["is_weekend"] = (dow >= 5).astype(float)
        for h in range(1, k_harm + 1):
            X[f"doy_sin_{h}"] = np.sin(2 * np.pi * h * doy / 365.25)
            X[f"doy_cos_{h}"] = np.cos(2 * np.pi * h * doy / 365.25)

    if include_mi:
        daily_mi = df.groupby("date_dt")["mi_clean"].transform("mean")
        X["mi_daily"] = daily_mi.astype(float)
        X["mi_resid"] = (df["mi_clean"] - daily_mi).astype(float)

    if include_qs:
        X["quote_signal"] = df["quote_signal"].astype(float)

    return X


def make_harmonic_matrix(dates: pd.Series, k: int = 4) -> np.ndarray:
    doy = dates.dt.dayofyear.values.astype(float)
    dow = dates.dt.dayofweek.values.astype(float)
    cols = [
        np.sin(2 * np.pi * dow / 7.0),
        np.cos(2 * np.pi * dow / 7.0),
        np.sin(4 * np.pi * dow / 7.0),
        np.cos(4 * np.pi * dow / 7.0),
    ]
    for h in range(1, k + 1):
        cols.append(np.sin(2 * np.pi * h * doy / 365.25))
        cols.append(np.cos(2 * np.pi * h * doy / 365.25))
    return np.column_stack(cols)


def metrics(y_true, y_pred) -> tuple[float, float, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100)
    return rmse, mae, mape


def run_expanding_cv(df: pd.DataFrame) -> None:
    folds = [
        ("Fold1: Jan-Jun -> Jul-Aug", "2025-07-01", "2025-09-01"),
        ("Fold2: Jan-Jul -> Aug-Sep", "2025-08-01", "2025-10-01"),
        ("Fold3: Jan-Aug -> Sep-Oct", "2025-09-01", "2025-11-01"),
    ]

    model_names = [
        "Ridge (Harmonic k=4)",
        "LGBM (no MI, no QS)",
        "XGB (no MI, no QS)",
        "HGB (no MI, no QS)",
        "Hybrid LGBM + Fourier",
        "Hybrid XGB + Fourier",
        "Ensemble (LGBM+XGB+Hyb)",
        "LGBM + MI (ablation)",
        "TRAP: LGBM + QS",
    ]
    results_clean = {m: [] for m in model_names}
    results_all = {m: [] for m in model_names}

    for fname, split_start, split_end in folds:
        tr_raw = df[df["date_dt"] < split_start].copy()
        va = df[(df["date_dt"] >= split_start) & (df["date_dt"] < split_end)].copy()
        # Clean extreme label outliers in training fold ONLY
        tr = tr_raw[(tr_raw["rpm"] >= 1.1) & (tr_raw["rpm"] <= 4.5)].copy()
        va_c = (va["rpm"] >= 1.1) & (va["rpm"] <= 4.5)
        w_med = float(tr["weight_clean"].median())
        y_tr_log = np.log(tr["rpm"].values)
        d_va = va["distance"].values
        y_va = va["posted_rate"].values

        X_tr = make_features(tr, w_med, include_time=True, k_harm=4)
        X_va = make_features(va, w_med, include_time=True, k_harm=4)
        X_tr_sp = make_features(tr, w_med, include_time=False)
        X_va_sp = make_features(va, w_med, include_time=False)
        H_tr = make_harmonic_matrix(tr["date_dt"], k=4)
        H_va = make_harmonic_matrix(va["date_dt"], k=4)

        preds = {}

        # 1. Ridge
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        ridge.fit(X_tr, y_tr_log)
        preds["Ridge (Harmonic k=4)"] = np.exp(ridge.predict(X_va)) * d_va

        # 2. LightGBM
        m_lgb = lgb.LGBMRegressor(
            n_estimators=700, learning_rate=0.04, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=30,
            reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1, verbose=-1
        )
        m_lgb.fit(X_tr, y_tr_log)
        preds["LGBM (no MI, no QS)"] = np.exp(m_lgb.predict(X_va)) * d_va

        # 3. XGBoost
        m_xgb = xgb.XGBRegressor(
            n_estimators=700, learning_rate=0.04, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
            reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1,
            tree_method="hist", verbosity=0
        )
        m_xgb.fit(X_tr, y_tr_log)
        preds["XGB (no MI, no QS)"] = np.exp(m_xgb.predict(X_va)) * d_va

        # 4. HistGradientBoosting
        m_hgb = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=30, l2_regularization=1.0, random_state=42
        )
        m_hgb.fit(X_tr, y_tr_log)
        preds["HGB (no MI, no QS)"] = np.exp(m_hgb.predict(X_va)) * d_va

        # 5. Hybrid LGBM spatial + Fourier Ridge
        time_hat = np.zeros(len(tr))
        for _ in range(2):
            m_sp_l = lgb.LGBMRegressor(
                n_estimators=600, learning_rate=0.04, num_leaves=31,
                subsample=0.8, colsample_bytree=0.8, min_child_samples=30,
                reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1, verbose=-1
            )
            m_sp_l.fit(X_tr_sp, y_tr_log - time_hat)
            sp_tr = m_sp_l.predict(X_tr_sp)
            hr = Ridge(alpha=5.0).fit(H_tr, y_tr_log - sp_tr)
            time_hat = hr.predict(H_tr)
        preds["Hybrid LGBM + Fourier"] = np.exp(m_sp_l.predict(X_va_sp) + hr.predict(H_va)) * d_va

        # 6. Hybrid XGB spatial + Fourier Ridge
        time_hat_x = np.zeros(len(tr))
        for _ in range(2):
            m_sp_x = xgb.XGBRegressor(
                n_estimators=600, learning_rate=0.04, max_depth=6,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
                reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1,
                tree_method="hist", verbosity=0
            )
            m_sp_x.fit(X_tr_sp, y_tr_log - time_hat_x)
            sp_tr_x = m_sp_x.predict(X_tr_sp)
            hr_x = Ridge(alpha=5.0).fit(H_tr, y_tr_log - sp_tr_x)
            time_hat_x = hr_x.predict(H_tr)
        preds["Hybrid XGB + Fourier"] = np.exp(m_sp_x.predict(X_va_sp) + hr_x.predict(H_va)) * d_va

        # 7. Ensemble
        preds["Ensemble (LGBM+XGB+Hyb)"] = (
            0.25 * preds["LGBM (no MI, no QS)"]
            + 0.25 * preds["XGB (no MI, no QS)"]
            + 0.25 * preds["Hybrid LGBM + Fourier"]
            + 0.25 * preds["Hybrid XGB + Fourier"]
        )

        # 8. LGBM + MI ablation
        X_tr_mi = make_features(tr, w_med, include_time=True, k_harm=4, include_mi=True)
        X_va_mi = make_features(va, w_med, include_time=True, k_harm=4, include_mi=True)
        m_mi = lgb.LGBMRegressor(
            n_estimators=700, learning_rate=0.04, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=30,
            random_state=42, n_jobs=-1, verbose=-1
        )
        m_mi.fit(X_tr_mi, y_tr_log)
        preds["LGBM + MI (ablation)"] = np.exp(m_mi.predict(X_va_mi)) * d_va

        # 9. TRAP: LGBM + QS
        X_tr_qs = make_features(tr, w_med, include_time=True, k_harm=4, include_mi=True, include_qs=True)
        X_va_qs = make_features(va, w_med, include_time=True, k_harm=4, include_mi=True, include_qs=True)
        m_qs = lgb.LGBMRegressor(
            n_estimators=700, learning_rate=0.04, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=30,
            random_state=42, n_jobs=-1, verbose=-1
        )
        m_qs.fit(X_tr_qs, y_tr_log)
        preds["TRAP: LGBM + QS"] = np.exp(m_qs.predict(X_va_qs)) * d_va

        print(f"\n--- {fname} (clean n={va_c.sum()}, all n={len(va)}) ---")
        for nm in model_names:
            rc = metrics(y_va[va_c], preds[nm][va_c])
            ra = metrics(y_va, preds[nm])
            results_clean[nm].append(rc)
            results_all[nm].append(ra)
            print(f"  {nm:26s} | CLEAN RMSE=${rc[0]:6.2f} MAE=${rc[1]:5.2f} MAPE={rc[2]:4.2f}% | ALL MAE=${ra[1]:6.2f}")

    print("\n" + "=" * 90)
    print("EXPANDING TEMPORAL CV MEAN ACROSS 3 FOLDS")
    print("=" * 90)
    for nm in model_names:
        rc = np.mean(results_clean[nm], axis=0)
        ra = np.mean(results_all[nm], axis=0)
        print(f"  {nm:26s} | CLEAN RMSE=${rc[0]:6.2f} MAE=${rc[1]:5.2f} MAPE={rc[2]:4.2f}% | ALL RMSE=${ra[0]:6.2f} MAE=${ra[1]:6.2f} MAPE={ra[2]:4.2f}%")


def run_trap_comparison(df: pd.DataFrame) -> None:
    """Compare Random 5-fold CV vs Temporal Holdout for the quote_signal trap."""
    print("\n" + "=" * 90)
    print("WHY RANDOM K-FOLD FAILS (quote_signal trap check)")
    print("=" * 90)
    clean = df[(df["rpm"] >= 1.1) & (df["rpm"] <= 4.5)].copy().reset_index(drop=True)
    w_med = float(clean["weight_clean"].median())
    X_qs = make_features(clean, w_med, include_time=True, k_harm=4, include_mi=True, include_qs=True)
    y_log = np.log(clean["rpm"].values)
    d = clean["distance"].values
    y_rate = clean["posted_rate"].values

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    maes_kf = []
    for tr_idx, va_idx in kf.split(X_qs):
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1, verbose=-1)
        m.fit(X_qs.iloc[tr_idx], y_log[tr_idx])
        p = np.exp(m.predict(X_qs.iloc[va_idx])) * d[va_idx]
        maes_kf.append(mean_absolute_error(y_rate[va_idx], p))
    print(f"  Random 5-fold CV (WITH quote_signal): MAE = ${np.mean(maes_kf):.2f} (MISLEADINGLY LOW?!)")

    # GroupKFold by pickup city (unseen cities check)
    print("\n" + "=" * 90)
    print("LEAVE-CITY-OUT 5-FOLD GROUPKFOLD (simulates 8 unseen cities in validation.csv)")
    print("=" * 90)
    X_clean = make_features(clean, w_med, include_time=True, k_harm=4, include_mi=False, include_qs=False)
    gkf = GroupKFold(n_splits=5)
    maes_g, mapes_g, rmses_g = [], [], []
    for tr_idx, va_idx in gkf.split(X_clean, y_log, groups=clean["pickup"]):
        m = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.04, num_leaves=31,
                              subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1)
        m.fit(X_clean.iloc[tr_idx], y_log[tr_idx])
        p = np.exp(m.predict(X_clean.iloc[va_idx])) * d[va_idx]
        r, ma, mp = metrics(y_rate[va_idx], p)
        rmses_g.append(r); maes_g.append(ma); mapes_g.append(mp)
    print(f"  LGBM Spatial+Harmonic (unseen pickup cities): RMSE=${np.mean(rmses_g):.2f} | MAE=${np.mean(maes_g):.2f} | MAPE={np.mean(mapes_g):.2f}%")


def main() -> None:
    df = preprocess(pd.read_csv("data/train_test.csv"))
    df["rpm"] = df["posted_rate"] / df["distance"]
    run_expanding_cv(df)
    run_trap_comparison(df)


if __name__ == "__main__":
    main()
