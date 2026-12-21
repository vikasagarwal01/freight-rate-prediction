"""Comprehensive exploratory data analysis for Freight Rate Prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd


def haversine_miles(lat1, lon1, lat2, lon2):
    R = 3958.8  # Earth radius in miles
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main() -> None:
    train = pd.read_csv("data/train_test.csv")
    val = pd.read_csv("data/validation.csv")
    dec = pd.read_csv("data/december_chart_inputs.csv")

    print_header("SHAPES & COLUMNS")
    print("train_test:", train.shape, list(train.columns))
    print("validation:", val.shape, list(val.columns))
    print("december:  ", dec.shape, list(dec.columns))

    print_header("DTYPES & MISSING VALUES")
    print("--- train_test ---")
    miss_tr = pd.DataFrame({
        "dtype": train.dtypes,
        "missing": train.isna().sum(),
        "pct": (train.isna().mean() * 100).round(3),
        "nunique": train.nunique(dropna=True),
    })
    print(miss_tr)

    print("\n--- validation ---")
    miss_va = pd.DataFrame({
        "dtype": val.dtypes,
        "missing": val.isna().sum(),
        "pct": (val.isna().mean() * 100).round(3),
        "nunique": val.nunique(dropna=True),
    })
    print(miss_va)

    print_header("DUPLICATES")
    print("train exact duplicates:", train.duplicated().sum())
    print("train dup load_id:", train["load_id"].duplicated().sum())
    feat_cols = [c for c in val.columns if c != "load_id"]
    print("train dup on all feature cols:", train.duplicated(subset=feat_cols).sum())
    print("train dup on (pickup,delivery,distance,equipment,weight,date):",
          train.duplicated(subset=["pickup", "delivery", "distance", "equipment", "weight", "date"]).sum())
    print("val exact duplicates:", val.duplicated().sum())
    print("val dup load_id:", val["load_id"].duplicated().sum())
    print("val dup on all feature cols:", val.duplicated(subset=feat_cols).sum())

    print_header("DATES")
    train["date_dt"] = pd.to_datetime(train["date"], errors="coerce")
    val["date_dt"] = pd.to_datetime(val["date"], errors="coerce")
    print("train bad dates:", train["date_dt"].isna().sum(),
          "range:", train["date_dt"].min(), "->", train["date_dt"].max(),
          "unique days:", train["date_dt"].nunique())
    print("val bad dates:", val["date_dt"].isna().sum(),
          "range:", val["date_dt"].min(), "->", val["date_dt"].max(),
          "unique days:", val["date_dt"].nunique())

    train["month"] = train["date_dt"].dt.to_period("M")
    val["month"] = val["date_dt"].dt.to_period("M")
    print("\ntrain counts by month:")
    print(train["month"].value_counts().sort_index())
    print("\nval counts by month:")
    print(val["month"].value_counts().sort_index())

    print_header("CATEGORICAL COLUMNS")
    for col in ["pickup", "delivery", "equipment"]:
        tr_vals = set(train[col].dropna().unique())
        va_vals = set(val[col].dropna().unique())
        print(f"\n[{col}] train nunique={len(tr_vals)}, val nunique={len(va_vals)}")
        print("  in val but not train:", sorted(va_vals - tr_vals))
        print("  in train but not val:", sorted(tr_vals - va_vals))
        if col == "equipment":
            print("  train counts:\n", train[col].value_counts(dropna=False))
            print("  val counts:\n", val[col].value_counts(dropna=False))

    print_header("NUMERIC QUANTILES (TRAIN)")
    num_cols_tr = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
                   "distance", "weight", "market_index", "quote_signal", "posted_rate"]
    qs = [0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1.0]
    print(train[num_cols_tr].quantile(qs).T.round(4).to_string())

    print_header("NUMERIC QUANTILES (VALIDATION)")
    num_cols_va = [c for c in num_cols_tr if c != "posted_rate"]
    print(val[num_cols_va].quantile(qs).T.round(4).to_string())

    print_header("NEGATIVE / ZERO / EXTREME VALUES")
    for name, df in [("train", train), ("val", val)]:
        for col in ["distance", "weight", "market_index", "quote_signal"]:
            s = df[col]
            print(f"{name:5s} {col:14s}: <=0: {(s <= 0).sum():5d} | <0: {(s < 0).sum():5d}")
    print(f"train posted_rate   : <=0: {(train['posted_rate'] <= 0).sum():5d} | <0: {(train['posted_rate'] < 0).sum():5d}")

    print_header("LAT/LON CONSISTENCY PER CITY")
    for city_col, lat_col, lon_col in [("pickup", "pickup_lat", "pickup_lon"),
                                        ("delivery", "delivery_lat", "delivery_lon")]:
        g = train.groupby(city_col)[[lat_col, lon_col]].nunique()
        inconsistent = g[(g[lat_col] > 1) | (g[lon_col] > 1)]
        print(f"train {city_col}: cities with >1 lat/lon: {len(inconsistent)}")
        if len(inconsistent) > 0:
            print(inconsistent.head(10))
        gv = val.groupby(city_col)[[lat_col, lon_col]].nunique()
        inc_v = gv[(gv[lat_col] > 1) | (gv[lon_col] > 1)]
        print(f"val   {city_col}: cities with >1 lat/lon: {len(inc_v)}")

    print_header("DISTANCE VS HAVERSINE DISTANCE")
    for name, df in [("train", train), ("val", val)]:
        hv = haversine_miles(df["pickup_lat"], df["pickup_lon"],
                             df["delivery_lat"], df["delivery_lon"])
        ratio = df["distance"] / hv.replace(0, np.nan)
        diff = df["distance"] - hv
        print(f"\n{name}: ratio=distance/haversine quantiles:")
        print(ratio.quantile([0, 0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999, 1.0]).round(4).to_string())
        print(f"{name}: count ratio > 2 or < 0.5: {((ratio > 2) | (ratio < 0.5)).sum()}")
        print(f"{name}: count ratio > 5 or < 0.2: {((ratio > 5) | (ratio < 0.2)).sum()}")
        print(f"{name}: |distance - haversine| > 500: {(diff.abs() > 500).sum()}")

    print_header("RATE PER MILE (RPM) & QUOTE_SIGNAL RELATIONSHIP (CRITICAL!)")
    train["rpm"] = train["posted_rate"] / train["distance"].replace(0, np.nan)
    train["qs_diff"] = train["quote_signal"] - train["rpm"]
    train["qs_ratio"] = train["quote_signal"] / train["rpm"]

    print("Overall train corr(quote_signal, rpm):",
          train[["quote_signal", "rpm"]].corr().iloc[0, 1].round(5))
    print("Overall train corr(market_index, rpm):",
          train[["market_index", "rpm"]].corr().iloc[0, 1].round(5))
    print("Overall train corr(quote_signal, posted_rate):",
          train[["quote_signal", "posted_rate"]].corr().iloc[0, 1].round(5))

    print("\nMonthly stats (train):")
    rows = []
    for m, g in train.groupby("month"):
        valid = g[g["distance"] > 0]
        rows.append({
            "month": str(m),
            "n": len(g),
            "rpm_mean": valid["rpm"].mean(),
            "rpm_med": valid["rpm"].median(),
            "qs_mean": valid["quote_signal"].mean(),
            "mi_mean": valid["market_index"].mean(),
            "corr_qs_rpm": valid["quote_signal"].corr(valid["rpm"]),
            "mae_qs_rpm": (valid["quote_signal"] - valid["rpm"]).abs().mean(),
            "corr_mi_rpm": valid["market_index"].corr(valid["rpm"]),
            "wt_mean": g["weight"].mean(),
            "dist_mean": g["distance"].mean(),
        })
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    print("\nMonthly stats (validation):")
    vrows = []
    for m, g in val.groupby("month"):
        vrows.append({
            "month": str(m),
            "n": len(g),
            "qs_mean": g["quote_signal"].mean(),
            "qs_std": g["quote_signal"].std(),
            "mi_mean": g["market_index"].mean(),
            "mi_std": g["market_index"].std(),
            "corr_qs_dist": g["quote_signal"].corr(g["distance"]),
            "corr_qs_mi": g["quote_signal"].corr(g["market_index"]),
            "wt_mean": g["weight"].mean(),
            "dist_mean": g["distance"].mean(),
        })
    print(pd.DataFrame(vrows).round(4).to_string(index=False))

    print("\nTrain corr(quote_signal, distance) by month:")
    for m, g in train.groupby("month"):
        print(f"  {m}: corr(qs, dist)={g['quote_signal'].corr(g['distance']):+.4f}  "
              f"corr(rpm, dist)={g['rpm'].corr(g['distance']):+.4f}  "
              f"corr(qs, mi)={g['quote_signal'].corr(g['market_index']):+.4f}")

    print_header("QUOTE_SIGNAL OUTLIERS & DIFFERENCE FROM RPM")
    print(train["qs_diff"].quantile([0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1.0]).round(4).to_string())

    print_header("LEXINGTON -> FORT WAYNE CHECK")
    sub = train[(train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne")]
    print(f"train Lexington->Fort Wayne count: {len(sub)}")
    if len(sub) > 0:
        print(sub[["date", "distance", "equipment", "weight", "market_index", "quote_signal", "posted_rate", "rpm"]].head(15).to_string(index=False))
    sub_v = val[(val["pickup"] == "Lexington") & (val["delivery"] == "Fort Wayne")]
    print(f"val Lexington->Fort Wayne count: {len(sub_v)}")
    if len(sub_v) > 0:
        print(sub_v[["date", "distance", "equipment", "weight", "market_index", "quote_signal"]].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
