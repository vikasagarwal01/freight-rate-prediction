# 2–3 Minute Loom Walkthrough Script

*Keep camera on, screen-share `reports/Freight_Rate_ML_Assessment_Report.docx`, `scorer_results/candidate_december.png`, and `src/train_and_predict.py`.*

---

## 0:00 – 0:25 | Intro & Objective
"Hi, I'm walking through my solution for the Freight Rate Prediction Challenge. We had 48,000 labeled loads from January to October 2025 to train on, and 12,000 future loads from November to December 2025 to predict, plus the 31-day fixed December curve for Lexington to Fort Wayne."

## 0:25 – 1:10 | Key EDA Findings & Data-Quality Issues
"Before modeling, I audited the data and caught four critical issues:
1. **`quote_signal` is a regime-flipping trap.** In Jan–Mar, Jun, and Sep it tracks rate-per-mile closely, but in Apr, May, Jul, and Oct it flips sign (`~4.14 − RPM`), and in Aug plus Nov–Dec validation it collapses into a mixed, zero-correlation signal. I dropped it completely.
2. **`market_index` diverges seasonally.** It drops sharply in Aug–Oct while posted RPM stays elevated, which actually hurt Sep–Oct validation by over $31 MAE when included.
3. **Label & feature hygiene:** 292 train and 145 validation rows had negative `weight` values (fixed with `abs(weight)`), ~1% missing weights were median-imputed with a missingness flag, and ~1.4% extreme target outliers outside $1.10–$4.50/mile were removed from training folds only.
4. **Unseen cities:** 8 cities—about 12% of validation rows—never appear in training, so I avoided city-ID encodings and used continuous coordinates, deltas, haversine distance, circuity, and bearing instead."

## 1:10 – 1:50 | Validation & Split Strategy
"Because we're forecasting future months, random K-fold leaks time and makes `quote_signal` look falsely amazing at $27 MAE—when under honest temporal validation it blows up to $73 MAE. I used **3-fold expanding temporal CV** (training Jan–Jun → Jul–Aug, Jan–Jul → Aug–Sep, and Jan–Aug → Sep–Oct), plus a **5-fold leave-city-out GroupKFold** to verify spatial generalization ($36.43 MAE, 1.55% MAPE)."

## 1:50 – 2:30 | Model Choice & Code Walkthrough
"In `src/train_and_predict.py`, I predict `log(posted_rate / distance)` using a weighted ensemble of **XGBoost (0.45), LightGBM (0.35), and HistGradientBoosting (0.20)** with periodic Fourier calendar harmonics (`k=4`) so seasonality extrapolates smoothly into December.
- Across the 3 temporal folds, the ensemble achieves **$52.24 MAE / 2.19% MAPE**, and **$40.18 MAE / 1.67% MAPE** on Sep–Oct.
- Running `score.py` validates all 12,000 predictions and produces the December chart—cleanly centered around $801.57 with the expected Thursday-peak / Sunday-trough weekly rhythm and no artifacts. Thanks for watching!"
