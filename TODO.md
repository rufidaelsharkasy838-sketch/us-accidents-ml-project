# Delivery checklist

- [ ] Acquire and checksum the original `US_Accidents_March23.csv`; never use the 500k sampled file.
- [x] Define supervised multiclass target and document intended accident-time use.
- [x] Create leakage policy excluding end-time/duration/post-event fields and identifiers.
- [x] Create chunked loader and deterministic time-aware split.
- [x] Create cleaning and quality-profile modules.
- [x] Create reproducible preprocessing module.
- [x] Create training entry point for three model families with recorded resources/timing.
- [x] Create evaluation, error-analysis, and SHAP entry points.
- [x] Create Streamlit application shell with working artifact loading and validation.
- [x] Create notebook scaffold with executable pipeline cells.
- [x] Create README, requirements, ignore rules, and compliance checklist.
- [x] Execute full-data cleaning/EDA and save actual quality reports and figures.
- [x] Train all three models on the complete eligible training partition.
- [x] Tune models using training-only time-aware validation and save actual comparisons.
- [x] Generate SHAP plots, error analysis, final report PDF, and tested model artifacts.
- [x] Run the complete test suite and Streamlit smoke test.
