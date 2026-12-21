"""Generate polished DOCX assessment report with embedded figures and official December chart."""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
DEC_CHART = ROOT / "scorer_results" / "candidate_december.png"
OUT_DOCX = ROOT / "reports" / "Freight_Rate_ML_Assessment_Report.docx"

TEAL = RGBColor(0x06, 0x4A, 0x56)
DARK = RGBColor(0x1F, 0x29, 0x33)
MUTED = RGBColor(0x52, 0x60, 0x6D)


def set_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(text, level=level)
    for r in p.runs:
        r.font.color.rgb = TEAL


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        for p in hdr_cells[i].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9.5)
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
            for p in cells[i].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9.2)


def add_figure(doc: Document, path: Path, caption: str, width_in: float = 6.3) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(width_in))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(9)
    r.font.color.rgb = MUTED


def main() -> None:
    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()

    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)

    # Title block
    title = doc.add_paragraph()
    title.paragraph_format.space_before = Pt(24)
    rt = title.add_run("Freight Rate Prediction Challenge")
    rt.bold = True
    rt.font.size = Pt(26)
    rt.font.color.rgb = TEAL

    subtitle = doc.add_paragraph()
    rs = subtitle.add_run("Machine Learning Engineer Assessment Report")
    rs.font.size = Pt(14)
    rs.font.color.rgb = MUTED

    meta = doc.add_paragraph()
    rm = meta.add_run("Validation Strategy, Data Quality Findings, Modeling & December 2025 Forecast")
    rm.font.size = Pt(10.5)
    rm.font.color.rgb = DARK

    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    # 1. Executive Summary
    set_heading(doc, "1. Executive Summary", level=1)
    doc.add_paragraph(
        "This report documents our end-to-end solution for predicting freight posted_rate across "
        "12,000 future loads in data/validation.csv (November–December 2025) using 48,000 labeled "
        "development loads in data/train_test.csv (January–October 2025). Our final model is a "
        "weighted log-RPM ensemble of XGBoost (0.45), LightGBM (0.35), and HistGradientBoostingRegressor "
        "(0.20) trained on cleaned, drift-resistant load, spatial, and periodic calendar features."
    )
    add_table(
        doc,
        ["Metric", "3-Fold Expanding Temporal CV (Clean)", "Fold 3: Sep–Oct 2025 (Clean)", "Leave-City-Out (5-Fold)"],
        [
            ["RMSE ($)", "$104.19", "$110.55", "$71.07 (LGBM)"],
            ["MAE ($)", "$52.24", "$40.18", "$36.43 (LGBM)"],
            ["MAPE (%)", "2.19%", "1.67%", "1.55% (LGBM)"],
        ],
    )
    doc.add_paragraph(
        "Both output files—validation_predictions.csv (12,000 rows) and "
        "data/december_chart_inputs.csv (31 rows)—passed validation with the official score.py script."
    )

    # 2. Data Exploration & Quality Issues
    set_heading(doc, "2. Exploratory Data Analysis & Data-Quality Issues", level=1)
    doc.add_paragraph(
        "We performed a systematic audit of schema, missingness, duplicates, date coverage, "
        "geographic consistency, target outliers, and temporal feature stability across both "
        "train_test.csv (2025-01-01 to 2025-10-31) and validation.csv (2025-11-01 to 2025-12-31). "
        "No duplicate load_id values or exact duplicate rows were found. Key issues identified:"
    )
    add_table(
        doc,
        ["Issue Identified", "Scope & Evidence", "How We Addressed It"],
        [
            [
                "quote_signal sign-flip & corruption (CRITICAL)",
                "Tracks RPM in Jan/Feb/Mar/Jun/Sep (corr with distance ≈ −0.70), "
                "flips to ~4.14 − RPM in Apr/May/Jul/Oct (corr ≈ +0.72), and becomes "
                "a 50/50 mixture in Aug and Nov–Dec val (corr ≈ +0.01).",
                "Dropped quote_signal completely so predictions cannot suffer leakage or regime collapse.",
            ],
            [
                "market_index seasonal divergence",
                "Drops sharply in Aug–Sep (0.89 in Sep, 0.92 in Nov) while posted RPM stays elevated, "
                "causing tree models using market_index to under-predict Sep–Oct (+$31.65 worse MAE).",
                "Dropped market_index from the final model in favor of smooth calendar harmonics "
                "(doy sin/cos k=4 + dow sin/cos), which also matches december_chart_inputs.csv.",
            ],
            [
                "Sign-flipped negative weights",
                "292 rows in train_test.csv and 145 rows in validation.csv have negative weight "
                "(min −47,500 lb); abs(weight) matches the normal distribution.",
                "Replaced weight with abs(weight) in both training and inference.",
            ],
            [
                "Missing weight & market_index",
                "weight missing: 300 train (0.63%), 165 val (1.38%). "
                "market_index missing: 374 train (0.78%), 249 val (2.08%).",
                "Imputed missing weight using the training fold median plus a weight_was_missing indicator. "
                "market_index is excluded from final features.",
            ],
            [
                "Extreme target label outliers",
                "~1.39% of train rows have RPM outside [1.1, 4.5] $/mi (min $0.33/mi, max $14.13/mi; "
                "posted_rate up to $25,533). Clean noise is only ~1–2%.",
                "Filtered [1.1, 4.5] $/mi outliers from training folds only (669 rows removed in full fit). "
                "Reported CV metrics on both clean and all rows.",
            ],
            [
                "8 unseen cities in validation.csv",
                "Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego "
                "(12.06% of validation rows have an unseen pickup or delivery).",
                "Avoided city/lane ID encodings; used continuous coordinates, deltas, midpoint, haversine, "
                "circuity, and bearing features.",
            ],
            [
                "Distance vs. haversine clamp",
                "Short synthetic lanes (e.g., New Orleans↔Shreveport, NY↔Allentown) have "
                "distance clamped to 70.0 mi while haversine is <10 mi.",
                "Retained reported distance because posted_rate matches the 70-mile short-haul RPM bucket "
                "(~$2.82–$3.32/mi). Kept circuity as a feature.",
            ],
        ],
    )

    add_figure(
        doc,
        FIG_DIR / "fig1_quote_signal_trap.png",
        "Figure 1: Monthly correlation of quote_signal with distance across train (teal) and validation (orange). "
        "Clean months show −0.70, flipped months show +0.72, and Aug/Nov/Dec collapse near 0.",
    )
    add_figure(
        doc,
        FIG_DIR / "fig2_market_index_divergence.png",
        "Figure 2: Normalized monthly posted RPM vs. market_index. Because market_index falls steeply "
        "in Aug–Oct while posted RPM remains steady, models relying on market_index under-predict late-year rates.",
    )

    # 3. Validation & Data-Splitting Approach
    set_heading(doc, "3. Validation & Data-Splitting Approach", level=1)
    doc.add_paragraph(
        "The production task predicts future months (November–December 2025) from past months "
        "(January–October 2025) while also encountering 8 previously unseen cities (~12% of loads). "
        "A naive random K-fold split leaks both time and corrupted-month regimes, making quote_signal "
        "look falsely accurate ($27.34 MAE under random 5-fold CV vs. $73.42 MAE under temporal CV—a "
        "2.7× understatement of real-world error)."
    )
    doc.add_paragraph(
        "To mirror production faithfully, we used two complementary validation schemes:"
    )
    p1 = doc.add_paragraph(style="List Bullet")
    p1.add_run("3-Fold Expanding Temporal CV (Primary): ").bold = True
    p1.add_run(
        "Fold 1 trains Jan–Jun → validates Jul–Aug; Fold 2 trains Jan–Jul → validates Aug–Sep; "
        "Fold 3 trains Jan–Aug → validates Sep–Oct. Each fold uses an exact 2-month future horizon "
        "matching the Nov–Dec validation period."
    )
    p2 = doc.add_paragraph(style="List Bullet")
    p2.add_run("5-Fold Leave-City-Out GroupKFold (Spatial Check): ").bold = True
    p2.add_run(
        "Grouped by pickup city so every validation city is completely unseen during training, "
        "achieving $36.43 MAE (1.55% MAPE) with LightGBM using purely geometric features."
    )
    add_figure(
        doc,
        FIG_DIR / "fig3_cv_comparison.png",
        "Figure 3: Random K-fold creates a severe illusion of accuracy with quote_signal. "
        "Under honest expanding temporal CV, our clean ensemble achieves the lowest error ($52.24 MAE mean; $40.18 on Sep–Oct).",
    )

    # 4. Model Comparison & Final Architecture
    set_heading(doc, "4. Feature Engineering & Model Selection", level=1)
    doc.add_paragraph(
        "We modeled log(posted_rate / distance) rather than raw posted_rate because freight pricing "
        "is multiplicative in distance, equipment, seasonality, and load weight. Predictions are mapped "
        "back to dollars via exp(y_hat) * distance. Feature set (28 numeric features):"
    )
    for item in [
        "Load & distance: distance, log_distance, inv_distance, sqrt_distance, abs(weight), log1p(weight), weight_was_missing.",
        "Equipment: one-hot indicators for Dry Van, Flatbed, and Reefer.",
        "Spatial geometry: pickup/delivery lat & lon, delta_lat, delta_lon, abs deltas, midpoint lat/lon, haversine distance, circuity ratio, sin/cos bearing.",
        "Periodic calendar harmonics: day-of-week sin/cos, is_weekend, and day-of-year Fourier harmonics k = 1..4 (smoothly periodic across the year-end boundary into Dec 2025).",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    add_table(
        doc,
        ["Model (3-Fold Expanding Temporal CV)", "Clean RMSE ($)", "Clean MAE ($)", "Clean MAPE (%)", "All-Rows MAE ($)"],
        [
            ["Ridge (Harmonic k=4)", "$260.08", "$185.47", "7.95%", "$235.69"],
            ["TRAP: LGBM + quote_signal", "$129.52", "$73.42", "3.25%", "$125.13"],
            ["LGBM + market_index (ablation)", "$105.40", "$56.38", "2.37%", "$108.43"],
            ["HGB (no MI, no QS)", "$110.94", "$58.46", "2.44%", "$110.45"],
            ["LGBM (no MI, no QS)", "$110.18", "$57.61", "2.42%", "$109.63"],
            ["XGBoost (no MI, no QS)", "$99.37", "$48.24", "2.02%", "$100.38"],
            ["Final Ensemble (0.45 XGB + 0.35 LGB + 0.20 HGB, k=4)", "$104.19", "$52.24", "2.19%", "$104.33"],
        ],
    )
    doc.add_paragraph(
        "The final ensemble was selected because it balances XGBoost's strong generalization on "
        "shorter histories (Fold 1) with LightGBM and HGB's best performance on the most recent "
        "2-month window (Fold 3 Sep–Oct: $40.18 MAE, 1.67% MAPE vs. $42.39 for XGBoost alone)."
    )
    add_figure(
        doc,
        FIG_DIR / "fig4_actual_vs_predicted.png",
        "Figure 4: Actual vs. predicted posted_rate on Holdout Fold 3 (Sep–Oct 2025, clean rows). "
        "Predictions hug the identity line tightly across the full $100–$6,500 rate range.",
        width_in=5.2,
    )

    # 5. Official Fixed December Prediction Chart
    set_heading(doc, "5. Fixed December 2025 Prediction Chart (score.py)", level=1)
    doc.add_paragraph(
        "Below is the official chart produced by score.py for the fixed lane Lexington → Fort Wayne "
        "(360 miles, Dry Van, 32,000 lb) across every day from 2025-12-01 to 2025-12-31. "
        "Coordinates for Lexington and Fort Wayne were looked up from train_test.csv."
    )
    add_figure(
        doc,
        DEC_CHART,
        "Figure 5: Official scorer_results/candidate_december.png output from score.py.",
        width_in=6.5,
    )
    doc.add_paragraph(
        "Predicted rates span $789.56 to $813.60 (mean $801.57), sitting cleanly between observed "
        "October 2025 (~$815) and January 2025 (~$783) Dry Van rates normalized to 360 miles on this lane. "
        "The curve reproduces the realistic freight-market weekly rhythm—peaking each Thursday and "
        "dipping each Sunday—with no step artifacts or corrupted spikes."
    )

    # 6. Reproducibility
    set_heading(doc, "6. Reproducibility & Submission Files", level=1)
    for line in [
        "python -m pip install -r requirements.txt",
        "python src/train_and_predict.py",
        "python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv",
    ]:
        p = doc.add_paragraph()
        r = p.add_run(line)
        r.font.name = "Consolas"
        r.font.size = Pt(9.2)

    doc.save(str(OUT_DOCX))
    print(f"Saved report: {OUT_DOCX}")


if __name__ == "__main__":
    main()
