# US Accidents Severity Prediction — Implementation Plan

## Scope
Educational multiclass classification of accident severity (`Severity` 1–4) from information available at accident start time. The project will process the complete original Kaggle file when available; EDA/SHAP subsets are explicitly documented and are not substitutes for the training partition.

## Architecture
- `src/data_loader.py`: metadata, chunked CSV loading, deterministic time-aware split.
- `src/data_cleaning.py`: quality profiling, validation, duplicate/missingness reports.
- `src/preprocessing.py`: leakage-safe feature engineering and sklearn-compatible transformers.
- `src/train.py`: full-partition training for SGD, LightGBM, and XGBoost where installed; resource-aware batch mode for SGD.
- `src/evaluate.py`: metrics, per-class reports, confusion matrices, error analysis.
- `src/explainability.py`: SHAP global/local explanations using documented representative rows.
- `app/app.py`: Streamlit analytics, prediction, model performance, XAI, and about pages.
- `notebooks/US_Accidents_Complete_Analysis.ipynb`: executable end-to-end narrative.

## Design direction
- **Options:** Nordic Traffic Intelligence (0.06); Editorial Safety Lab (0.08); Midnight Operations Console (0.05).
- **Chosen movement:** Midnight Operations Console, combining dark navy surfaces with electric-blue telemetry accents and severity colors.
- **Principles:** evidence first, dense but readable operational cards, accessible severity encoding, every displayed metric tied to generated artifacts.
- **Palette:** deep navy/charcoal base; electric blue for controls; teal for positive signals; green/amber/orange/red for severity 1–4.
- **Layout:** persistent sidebar navigation with wide analytical canvas and asymmetric KPI/visual sections rather than a plain form.
- **Signature elements:** radar-like traffic mark, slim blue status rail, severity chips.
- **Interaction:** filters affect displayed data only; prediction uses the saved pipeline and never retrains.
- **Typography:** Inter/system sans for UI, tabular numerals for metrics.
- **Brand essence:** a transparent accident-severity workbench for students and safety analysts; rigorous, clear, auditable.

## Resource constraint
The current sandbox has 39 GB free disk and about 10 GiB available RAM. The original CSV is about 3.06 GB and should be handled with Polars/DuckDB/chunking. Tree models may require a larger training environment; the code will fail loudly with a portability instruction rather than silently sample or fabricate results.
