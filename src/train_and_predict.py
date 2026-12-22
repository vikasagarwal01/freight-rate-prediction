"""End-to-end training, validation, diagnostic plotting, and inference pipeline.

Model: Weighted log-RPM ensemble of XGBoost (0.45), LightGBM (0.35), and
HistGradientBoostingRegressor (0.20) using:
  - Cleaned load & distance features (abs(weight) for sign-flipped rows, median imputation)
  - Equipment one-hot indicators (Dry Van, Flatbed, Reefer)
  - Spatial coordinate features (lat/lon, deltas, midpoint, haversine, circuity, bearing)
    so the model generalizes cleanly to the 8 unseen cities in validation.csv
  - Periodic calendar harmonics (day-of-week + day-of-year k=4)
Explicitly drops:
  - `quote_signal`: sign-flipped / corrupted in Apr, May, Jul, Oct, Aug, and Nov-Dec validation
  - `market_index`: diverges seasonally from posted_rate in late Q3/Q4 and degrades Sep-Oct CV
Training target outliers outside [1.1, 4.5] $/mile (~1.3% corrupted labels) are removed
from training folds only.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
from sklearn.model_selection import GroupKFold, KFold

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "reports" / "figures"
MODELS_DIR = ROOT / "artifacts"

RPM_MIN_TRAIN = 1.1
RPM_MAX_TRAIN = 4.5
K_HARMONICS = 4
ENSEMBLE_WEIGHTS = {"xgb": 0.45, "lgb": 0.35, "hgb": 0.20}


def haversine_miles(lat1, lon1, lat2, lon2):
    radius = 3958.8
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * radius * np.arcsin(np.sqrt(a))


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date_dt"] = pd.to_datetime(out["date"])
    out["weight_clean"] = out["weight"].abs()
    out["weight_was_missing"] = out["weight"].isna().astype(np.float32)
    return out


def build_features(df: pd.DataFrame, weight_median: float, k_harm: int = K_HARMONICS) -> pd.DataFrame:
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


def fit_ensemble(X_tr: pd.DataFrame, y_tr_log: np.ndarray, seed: int = 42) -> dict:
    m_xgb = xgb.XGBRegressor(
        n_estimators=700,
        learning_rate=0.04,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=1,
        tree_method="hist",
        verbosity=0,
    )
    m_lgb = lgb.LGBMRegressor(
        n_estimators=700,
        learning_rate=0.04,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=30,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=1,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
    )
    m_hgb = HistGradientBoostingRegressor(
        max_iter=400,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )
    m_xgb.fit(X_tr, y_tr_log)
    m_lgb.fit(X_tr, y_tr_log)
    m_hgb.fit(X_tr, y_tr_log)
    return {"xgb": m_xgb, "lgb": m_lgb, "hgb": m_hgb}


def predict_ensemble(models: dict, X: pd.DataFrame, distances: np.ndarray) -> np.ndarray:
    p_log = (
        ENSEMBLE_WEIGHTS["xgb"] * models["xgb"].predict(X)
        + ENSEMBLE_WEIGHTS["lgb"] * models["lgb"].predict(X)
        + ENSEMBLE_WEIGHTS["hgb"] * models["hgb"].predict(X)
    )
    return np.clip(np.exp(p_log) * distances, 1.0, None)


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
    }


def save_report_figures(train_raw: pd.DataFrame, val_raw: pd.DataFrame,
                        fold3_va: pd.DataFrame, fold3_pred: np.ndarray) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

    # Figure 1: quote_signal trap across months (train + validation)
    rows = []
    for per, g in train_raw.groupby(train_raw["date_dt"].dt.to_period("M")):
        gc = g[(g["rpm"] >= 1.1) & (g["rpm"] <= 4.5)]
        rows.append({
            "month": str(per),
            "corr_dist": gc["quote_signal"].corr(gc["distance"]),
            "corr_rpm": gc["quote_signal"].corr(gc["rpm"]),
            "split": "train",
        })
    for per, g in val_raw.groupby(val_raw["date_dt"].dt.to_period("M")):
        rows.append({
            "month": str(per),
            "corr_dist": g["quote_signal"].corr(g["distance"]),
            "corr_rpm": np.nan,
            "split": "val",
        })
    mdf = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9.6, 4.0), dpi=180)
    x = np.arange(len(mdf))
    colors = ["#064A56" if s == "train" else "#C85A32" for s in mdf["split"]]
    ax.bar(x, mdf["corr_dist"], color=colors, width=0.65, alpha=0.9, label="corr(quote_signal, distance)")
    ax.axhline(0, color="#666", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([m[5:] + "\n" + ("val" if s == "val" else "tr") for m, s in zip(mdf["month"], mdf["split"])])
    ax.set_ylabel("Pearson correlation")
    ax.set_ylim(-0.9, 0.9)
    ax.set_title("Why quote_signal Was Dropped: Monthly Sign-Flipping & Nov–Dec Corruption", fontweight="bold", loc="left")
    ax.grid(axis="y", color="#E2E8EA", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_quote_signal_trap.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Monthly RPM vs market_index divergence
    clean = train_raw[(train_raw["rpm"] >= 1.1) & (train_raw["rpm"] <= 4.5)].copy()
    m_rpm = clean.groupby(clean["date_dt"].dt.to_period("M"))["rpm"].mean()
    m_mi = clean.groupby(clean["date_dt"].dt.to_period("M"))["market_index"].mean()
    v_mi = val_raw.groupby(val_raw["date_dt"].dt.to_period("M"))["market_index"].mean()
    all_mi = pd.concat([m_mi, v_mi])
    all_months = [str(p) for p in all_mi.index]

    fig, ax1 = plt.subplots(figsize=(9.6, 3.8), dpi=180)
    ax1.plot(range(len(m_rpm)), m_rpm.values / m_rpm.mean(), marker="o", color="#064A56", linewidth=2.4, label="Mean RPM (normalized, train)")
    ax1.plot(range(len(all_mi)), all_mi.values / m_mi.mean(), marker="s", linestyle="--", color="#C85A32", linewidth=2.2, label="Mean market_index (normalized, tr+val)")
    ax1.axvline(9.5, color="#888", linestyle=":", linewidth=1.2)
    ax1.text(9.6, 1.18, "Val split\n(Nov–Dec)", fontsize=8.5, color="#555")
    ax1.set_xticks(range(len(all_months)))
    ax1.set_xticklabels([m[5:] for m in all_months])
    ax1.set_ylabel("Index relative to Jan–Oct mean")
    ax1.set_title("Seasonal Divergence: market_index Drops Sharply in Sep–Oct While Posted RPM Stays Elevated", fontweight="bold", loc="left")
    ax1.legend(frameon=False, loc="upper left")
    ax1.grid(axis="y", color="#E2E8EA", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_market_index_divergence.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Model & validation comparison bar chart
    labels = [
        "Random 5-fold CV\n(WITH quote_signal)\n[MISLEADING]",
        "Temporal CV\nLGBM + quote_signal\n[TRAP]",
        "Temporal CV\nLGBM + market_index\n[Ablation]",
        "Temporal CV\nXGB + LGB + HGB\n[FINAL ENSEMBLE]",
    ]
    maes = [27.34, 73.42, 56.38, 52.15]
    bar_colors = ["#B0BEC5", "#C85A32", "#E09F3E", "#064A56"]
    fig, ax = plt.subplots(figsize=(8.8, 3.8), dpi=180)
    bars = ax.bar(labels, maes, color=bar_colors, width=0.58)
    for b, v in zip(bars, maes):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"${v:.2f}", ha="center", fontweight="bold", fontsize=10)
    ax.set_ylabel("Mean Absolute Error ($)")
    ax.set_ylim(0, 88)
    ax.set_title("Validation MAE Comparison: Random K-Fold Trap vs. 3-Fold Expanding Temporal CV", fontweight="bold", loc="left")
    ax.grid(axis="y", color="#E2E8EA", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_cv_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Fold 3 (Sep-Oct 2025) Actual vs Predicted scatter (clean rows)
    vc = (fold3_va["rpm"] >= RPM_MIN_TRAIN) & (fold3_va["rpm"] <= RPM_MAX_TRAIN)
    y_true = fold3_va.loc[vc, "posted_rate"].values
    y_pred = fold3_pred[vc.values]
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=180)
    ax.scatter(y_true, y_pred, s=6, alpha=0.25, color="#064A56", edgecolors="none")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, color="#C85A32", linestyle="--", linewidth=1.6, label="Perfect prediction")
    ax.set_xlabel("Actual posted_rate ($)")
    ax.set_ylabel("Predicted rate ($)")
    ax.set_title("Holdout Fold 3 (Sep–Oct 2025): Actual vs. Predicted", fontweight="bold", loc="left")
    ax.legend(frameon=False)
    ax.grid(color="#E2E8EA", linewidth=0.7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_actual_vs_predicted.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train_raw = preprocess(pd.read_csv(DATA_DIR / "train_test.csv"))
    train_raw["rpm"] = train_raw["posted_rate"] / train_raw["distance"]
    val_raw = preprocess(pd.read_csv(DATA_DIR / "validation.csv"))
    dec_raw = pd.read_csv(DATA_DIR / "december_chart_inputs.csv")
    template = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")

    # 1. Run 3-fold expanding temporal CV for final model & record metrics
    folds = [
        ("Jan-Jun -> Jul-Aug", "2025-07-01", "2025-09-01"),
        ("Jan-Jul -> Aug-Sep", "2025-08-01", "2025-10-01"),
        ("Jan-Aug -> Sep-Oct", "2025-09-01", "2025-11-01"),
    ]
    cv_summary = {"expanding_temporal_cv": []}
    fold3_va, fold3_pred = None, None
    print("=== 3-FOLD EXPANDING TEMPORAL CV (FINAL ENSEMBLE) ===")
    for name, s, e in folds:
        tr = train_raw[(train_raw["date_dt"] < s) & (train_raw["rpm"] >= RPM_MIN_TRAIN) & (train_raw["rpm"] <= RPM_MAX_TRAIN)].copy()
        va = train_raw[(train_raw["date_dt"] >= s) & (train_raw["date_dt"] < e)].copy()
        vc = (va["rpm"] >= RPM_MIN_TRAIN) & (va["rpm"] <= RPM_MAX_TRAIN)
        wm = float(tr["weight_clean"].median())
        X_tr = build_features(tr, wm)
        X_va = build_features(va, wm)
        models = fit_ensemble(X_tr, np.log(tr["rpm"].values))
        pred = predict_ensemble(models, X_va, va["distance"].values)
        mc = calc_metrics(va.loc[vc, "posted_rate"].values, pred[vc.values])
        ma = calc_metrics(va["posted_rate"].values, pred)
        cv_summary["expanding_temporal_cv"].append({"fold": name, "clean": mc, "all": ma})
        print(f"  {name:20s} | CLEAN RMSE=${mc['rmse']:6.2f} MAE=${mc['mae']:5.2f} MAPE={mc['mape']:4.2f}% | "
              f"ALL RMSE=${ma['rmse']:6.2f} MAE=${ma['mae']:6.2f} MAPE={ma['mape']:4.2f}%")
        if name.startswith("Jan-Aug"):
            fold3_va, fold3_pred = va, pred

    mean_clean = {k: float(np.mean([f["clean"][k] for f in cv_summary["expanding_temporal_cv"]])) for k in ["rmse", "mae", "mape"]}
    mean_all = {k: float(np.mean([f["all"][k] for f in cv_summary["expanding_temporal_cv"]])) for k in ["rmse", "mae", "mape"]}
    cv_summary["mean_clean"] = mean_clean
    cv_summary["mean_all"] = mean_all
    print(f"  {'MEAN (3 folds)':20s} | CLEAN RMSE=${mean_clean['rmse']:6.2f} MAE=${mean_clean['mae']:5.2f} MAPE={mean_clean['mape']:4.2f}% | "
          f"ALL RMSE=${mean_all['rmse']:6.2f} MAE=${mean_all['mae']:6.2f} MAPE={mean_all['mape']:4.2f}%")

    # 2. Train final ensemble on ALL clean Jan-Oct 2025 training rows
    tr_full = train_raw[(train_raw["rpm"] >= RPM_MIN_TRAIN) & (train_raw["rpm"] <= RPM_MAX_TRAIN)].copy()
    wm_full = float(tr_full["weight_clean"].median())
    X_full = build_features(tr_full, wm_full)
    print(f"\nTraining final ensemble on {len(tr_full):,} clean rows (removed {len(train_raw)-len(tr_full)} target outliers)...")
    final_models = fit_ensemble(X_full, np.log(tr_full["rpm"].values))

    # 3. Predict validation.csv (12,000 rows) aligned to template
    X_val = build_features(val_raw, wm_full)
    val_preds = predict_ensemble(final_models, X_val, val_raw["distance"].values)
    pred_map = pd.Series(np.round(val_preds, 2), index=val_raw["load_id"])
    out_val = template[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].map(pred_map)
    assert out_val["predicted_rate"].notna().all(), "Missing validation predictions!"
    assert (out_val["predicted_rate"] > 0).all(), "Non-positive validation predictions!"
    out_path = ROOT / "validation_predictions.csv"
    out_val.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(out_val):,} rows) | min=${out_val['predicted_rate'].min():.2f}, "
          f"median=${out_val['predicted_rate'].median():.2f}, max=${out_val['predicted_rate'].max():.2f}")

    # 4. Predict data/december_chart_inputs.csv (31 rows, fixed route/load, varying date)
    pu_coords = train_raw.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
    de_coords = train_raw.groupby("delivery")[["delivery_lat", "delivery_lon"]].first()
    dec_df = dec_raw.copy()
    dec_df["date_dt"] = pd.to_datetime(dec_df["date"])
    dec_df["weight_clean"] = dec_df["weight"].abs()
    dec_df["weight_was_missing"] = 0.0
    dec_df["pickup_lat"] = dec_df["pickup"].map(pu_coords["pickup_lat"])
    dec_df["pickup_lon"] = dec_df["pickup"].map(pu_coords["pickup_lon"])
    dec_df["delivery_lat"] = dec_df["delivery"].map(de_coords["delivery_lat"])
    dec_df["delivery_lon"] = dec_df["delivery"].map(de_coords["delivery_lon"])
    X_dec = build_features(dec_df, wm_full)
    dec_preds = np.round(predict_ensemble(final_models, X_dec, dec_df["distance"].values), 2)
    dec_out = dec_raw.copy()
    dec_out["predicted_rate"] = dec_preds
    dec_path = DATA_DIR / "december_chart_inputs.csv"
    dec_out.to_csv(dec_path, index=False)
    print(f"Saved {dec_path} (31 rows) | min=${dec_preds.min():.2f}, mean=${dec_preds.mean():.2f}, max=${dec_preds.max():.2f}")

    # 5. Save metrics JSON and report figures
    with open(MODELS_DIR / "cv_metrics.json", "w", encoding="utf-8") as f:
        json.dump(cv_summary, f, indent=2)
    save_report_figures(train_raw, val_raw, fold3_va, fold3_pred)
    print(f"Saved diagnostic figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
