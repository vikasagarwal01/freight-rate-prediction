"""Deep-dive EDA on anomalies, quote_signal corruption, outliers, and target structure."""
from __future__ import annotations

import numpy as np
import pandas as pd


def haversine_miles(lat1, lon1, lat2, lon2):
    R = 3958.8
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def main() -> None:
    train = pd.read_csv("data/train_test.csv")
    val = pd.read_csv("data/validation.csv")
    train["date_dt"] = pd.to_datetime(train["date"])
    val["date_dt"] = pd.to_datetime(val["date"])
    train["month"] = train["date_dt"].dt.to_period("M")
    val["month"] = val["date_dt"].dt.to_period("M")
    train["rpm"] = train["posted_rate"] / train["distance"]

    print("=== 1. NEGATIVE WEIGHT CHECK ===")
    neg_w = train[train["weight"] < 0]
    pos_w = train[train["weight"] > 0]
    print("train neg weight abs() quantiles:", neg_w["weight"].abs().quantile([0, 0.25, 0.5, 0.75, 1.0]).round(1).to_dict())
    print("train pos weight quantiles:      ", pos_w["weight"].quantile([0, 0.25, 0.5, 0.75, 1.0]).round(1).to_dict())
    print("val   neg weight abs() quantiles:", val[val["weight"] < 0]["weight"].abs().quantile([0, 0.25, 0.5, 0.75, 1.0]).round(1).to_dict())
    print("val   pos weight quantiles:      ", val[val["weight"] > 0]["weight"].quantile([0, 0.25, 0.5, 0.75, 1.0]).round(1).to_dict())
    # Check if negative weight has same RPM/rate behavior
    print("train neg weight mean rpm:", neg_w["rpm"].mean().round(4), "pos weight mean rpm:", pos_w["rpm"].mean().round(4))

    print("\n=== 2. DISTANCE / HAVERSINE ANOMALIES ===")
    for name, df in [("train", train), ("val", val)]:
        df = df.copy()
        df["hv"] = haversine_miles(df["pickup_lat"], df["pickup_lon"],
                                   df["delivery_lat"], df["delivery_lon"])
        df["ratio"] = df["distance"] / df["hv"]
        bad = df[df["ratio"] > 2.0].sort_values("ratio", ascending=False)
        print(f"\n{name} ratio > 2.0 count={len(bad)}:")
        cols = ["load_id", "pickup", "delivery", "distance", "hv", "ratio", "date"]
        if "posted_rate" in df.columns:
            cols += ["posted_rate", "rpm"]
        print(bad[cols].head(12).round(2).to_string(index=False))

    print("\n=== 3. POSTED_RATE / RPM OUTLIERS IN TRAIN ===")
    print("RPM quantiles:")
    print(train["rpm"].quantile([0, 0.001, 0.005, 0.01, 0.05, 0.5, 0.95, 0.99, 0.995, 0.999, 1.0]).round(4).to_dict())
    hi = train[train["rpm"] > 5.0]
    lo = train[train["rpm"] < 1.0]
    print(f"RPM > 5.0 count: {len(hi)} ({len(hi)/len(train)*100:.3f}%)")
    print(hi[["load_id", "pickup", "delivery", "distance", "equipment", "weight", "date", "quote_signal", "posted_rate", "rpm"]].head(12).to_string(index=False))
    print(f"RPM < 1.0 count: {len(lo)} ({len(lo)/len(train)*100:.3f}%)")
    print(lo[["load_id", "pickup", "delivery", "distance", "equipment", "weight", "date", "quote_signal", "posted_rate", "rpm"]].head(10).to_string(index=False))

    # Check if extreme RPM outliers occur on specific days or randomly
    print("\nTop 10 months for RPM > 5:")
    print(hi["month"].value_counts().sort_index())
    print("Ratio posted_rate / (quote_signal * distance) for RPM > 5 (median):",
          (hi["posted_rate"] / (hi["quote_signal"] * hi["distance"])).median().round(3))

    # Check histogram of ratio rpm / quote_signal in Jan (clean month)
    jan = train[train["month"] == "2025-01"]
    print("\nJan rpm/qs quantiles:", (jan["rpm"] / jan["quote_signal"]).quantile([0, 0.001, 0.01, 0.5, 0.99, 0.999, 1.0]).round(3).to_dict())
    print("Jan (rpm > 5) count:", (jan["rpm"] > 5).sum())

    print("\n=== 4. QUOTE_SIGNAL CORRUPTION MECHANISM ===")
    for m in ["2025-01", "2025-04", "2025-08"]:
        g = train[(train["month"] == m) & (train["rpm"] < 4.5)]
        s = g["quote_signal"] + g["rpm"]
        d = g["quote_signal"] - g["rpm"]
        print(f"{m}: std(qs - rpm)={d.std():.4f}, mean={d.mean():.4f} | std(qs + rpm)={s.std():.4f}, mean={s.mean():.4f}")
    # Check August by day
    aug = train[(train["month"] == "2025-08") & (train["rpm"] < 4.5)]
    print("\nAugust daily corr(qs, dist) sample:")
    aug_daily = aug.groupby("date").apply(lambda x: pd.Series({
        "n": len(x),
        "corr_qs_rpm": x["quote_signal"].corr(x["rpm"]),
        "corr_qs_dist": x["quote_signal"].corr(x["distance"]),
        "mae_qs_rpm": (x["quote_signal"] - x["rpm"]).abs().mean(),
    }), include_groups=False)
    print(aug_daily.head(15).round(3).to_string())
    print("...")
    print(aug_daily.tail(15).round(3).to_string())

    print("\n=== 5. UNSEEN CITIES IN VALIDATION ===")
    tr_cities = set(train["pickup"].unique()) | set(train["delivery"].unique())
    unseen_pu = ~val["pickup"].isin(tr_cities)
    unseen_de = ~val["delivery"].isin(tr_cities)
    print(f"val unseen pickup:   {unseen_pu.sum()} ({unseen_pu.mean()*100:.2f}%)")
    print(f"val unseen delivery: {unseen_de.sum()} ({unseen_de.mean()*100:.2f}%)")
    print(f"val either unseen:   {(unseen_pu | unseen_de).sum()} ({(unseen_pu | unseen_de).mean()*100:.2f}%)")
    # Also check unseen exact lanes
    tr_lanes = set(zip(train["pickup"], train["delivery"]))
    va_lanes = list(zip(val["pickup"], val["delivery"]))
    unseen_lane = sum(1 for l in va_lanes if l not in tr_lanes)
    print(f"val unseen exact lane (pickup,delivery): {unseen_lane} ({unseen_lane/len(val)*100:.2f}%)")

    print("\n=== 6. CLEAN TARGET STRUCTURE (RPM < 4.5) ===")
    clean = train[train["rpm"] < 4.5].copy()
    clean["dow"] = clean["date_dt"].dt.dayofweek
    clean["day"] = clean["date_dt"].dt.day
    print("Mean RPM by equipment:")
    print(clean.groupby("equipment")["rpm"].agg(["count", "mean", "median", "std"]).round(4))
    print("\nMean RPM by day of week (0=Mon..6=Sun):")
    print(clean.groupby("dow")["rpm"].agg(["count", "mean", "median"]).round(4))
    print("\nMean RPM by distance bucket:")
    clean["dist_bin"] = pd.cut(clean["distance"], [0, 150, 300, 500, 800, 1200, 1800, 2500, 4000])
    print(clean.groupby("dist_bin", observed=True)["rpm"].agg(["count", "mean", "median"]).round(4))
    print("\nMean RPM by weight bucket (using abs weight):")
    clean["abs_w"] = clean["weight"].abs()
    clean["wt_bin"] = pd.cut(clean["abs_w"], [0, 15000, 25000, 30000, 35000, 40000, 50000])
    print(clean.groupby("wt_bin", observed=True)["rpm"].agg(["count", "mean", "median"]).round(4))

    print("\nMonthly RPM vs market_index (clean):")
    mm = clean.groupby("month").agg(
        rpm_mean=("rpm", "mean"),
        rpm_med=("rpm", "median"),
        mi_mean=("market_index", "mean"),
    )
    print(mm.round(4))
    print("Corr(monthly rpm_mean, monthly mi_mean):", mm["rpm_mean"].corr(mm["mi_mean"]).round(4))

    print("\n=== 7. MARKET_INDEX DAILY VS MONTHLY ===")
    daily_tr = clean.groupby("date_dt").agg(
        rpm_mean=("rpm", "mean"),
        mi_mean=("market_index", "mean"),
        mi_std=("market_index", "std"),
        n=("rpm", "size"),
    )
    print("Daily corr(rpm_mean, mi_mean):", daily_tr["rpm_mean"].corr(daily_tr["mi_mean"]).round(4))
    print("Within-month detrended daily corr(rpm_mean, mi_mean):")
    daily_tr["month"] = daily_tr.index.to_period("M")
    daily_tr["rpm_dm"] = daily_tr["rpm_mean"] - daily_tr.groupby("month")["rpm_mean"].transform("mean")
    daily_tr["mi_dm"] = daily_tr["mi_mean"] - daily_tr.groupby("month")["mi_mean"].transform("mean")
    print("  detrended:", daily_tr["rpm_dm"].corr(daily_tr["mi_dm"]).round(4))
    print("\nSample Oct 2025 daily mi vs rpm:")
    print(daily_tr[daily_tr.index >= "2025-10-15"].round(4).to_string())

    print("\nSample Nov/Dec 2025 validation daily mi_mean:")
    daily_val = val.groupby("date_dt").agg(mi_mean=("market_index", "mean"), n=("load_id", "size"))
    print("Nov min/max daily mi_mean:", daily_val[daily_val.index < "2025-12-01"]["mi_mean"].agg(["min", "mean", "max"]).round(4).to_dict())
    print("Dec min/max daily mi_mean:", daily_val[daily_val.index >= "2025-12-01"]["mi_mean"].agg(["min", "mean", "max"]).round(4).to_dict())
    print(daily_val[daily_val.index >= "2025-12-15"].round(4).to_string())


if __name__ == "__main__":
    main()
