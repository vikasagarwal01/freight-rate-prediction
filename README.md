# Freight Rate Prediction Challenge

End-to-end ML pipeline predicting freight `posted_rate` for 12,000 future loads (`data/validation.csv`, Nov–Dec 2025) from 48,000 labeled development loads (`data/train_test.csv`, Jan–Oct 2025).

## Key Highlights

- **Caught the `quote_signal` trap**: `quote_signal` tracks rate-per-mile in Jan/Feb/Mar/Jun/Sep, flips to `~4.14 − RPM` in Apr/May/Jul/Oct, and collapses to a corrupted mixture in Aug and Nov–Dec validation. Under naive random 5-fold CV it falsely appears to achieve **$27.34 MAE**, while degrading honest temporal CV to **$73.42 MAE**.
- **Avoided `market_index` seasonal divergence**: `market_index` drops sharply in Aug–Oct while posted RPM remains steady, hurting Sep–Oct CV by **+$31.65 MAE** when included.
- **Data cleaning**: fixed sign-flipped negative `weight` values (292 train / 145 val), median-imputed missing `weight`, and filtered extreme target outliers outside `[1.1, 4.5] $/mi` from training folds only (~1.39%).
- **Spatial generalization**: 8 cities (~12% of validation rows) never appear in `train_test.csv`. Using continuous geometric features (`lat/lon`, deltas, midpoint, haversine, circuity, bearing) yields **$36.43 MAE (1.55% MAPE)** on 5-fold leave-city-out CV.
- **Final model**: Weighted `log(RPM)` ensemble of **XGBoost (0.45) + LightGBM (0.35) + HistGradientBoostingRegressor (0.20)** with periodic Fourier calendar harmonics (`k=4`) and deterministic settings (`n_jobs=1`, LightGBM `deterministic=True` / `force_col_wise=True`, HGB `early_stopping=False`).
  - 3-fold expanding temporal CV mean (clean): **RMSE $103.82 | MAE $52.15 | MAPE 2.20%**
  - Fold 3 (Sep–Oct 2025, clean): **RMSE $110.89 | MAE $40.50 | MAPE 1.68%**

## Setup & Run Instructions

Tested on **Python 3.14.4** with exact pinned versions in `requirements.txt` for reproducible results:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

python -m pip install -r requirements.txt

# 1. Train, run 3-fold expanding temporal CV, generate predictions & figures
python src/train_and_predict.py

# 2. Validate outputs and create scorer_results/candidate_december.png
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv

# 3. Rebuild DOCX assessment report
python src/build_report.py
```

## Repository Structure

```text
├── data/
│   ├── train_test.csv                    # 48,000 labeled dev loads (Jan–Oct 2025)
│   ├── validation.csv                    # 12,000 loads to predict (Nov–Dec 2025)
│   ├── validation_predictions_template.csv
│   └── december_chart_inputs.csv         # Filled 31-day Lexington -> Fort Wayne curve
├── src/
│   ├── eda.py                            # Initial schema, missingness & corruption audit
│   ├── eda_deep.py                       # Deep dive on outliers, quote_signal & market_index
│   ├── inspect_time_and_mi.py            # Seasonality & market_index divergence checks
│   ├── check_target_formula.py           # Residual & city-effect diagnostics
│   ├── check_spectrum.py                 # Harmonic / spectral check of rate seasonality
│   ├── check_december_and_ensemble.py    # Harmonic order & ensemble blend evaluation
│   ├── validate_and_explore.py           # Feature ablations & target formulation tests
│   ├── benchmark_models.py               # Expanding temporal CV, GroupKFold & K-fold trap test
│   ├── train_and_predict.py              # Reproducible final training, inference & plots
│   └── build_report.py                   # Generates DOCX report with embedded charts
├── artifacts/
│   └── cv_metrics.json                   # Saved CV metrics
├── score.py                              # Provided official validator & chart generator
├── validation_predictions.csv            # Final 12,000 predictions (load_id,predicted_rate)
└── requirements.txt
```
