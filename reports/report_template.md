# US Accidents Severity Prediction

## Abstract
This report documents an educational, leakage-aware multiclass classification pipeline for accident severity. Numeric results are intentionally omitted until the original full Kaggle file is processed and artifacts are saved.

## Problem and dataset
The target is `Severity` (1–4). The official source is the Kaggle US Accidents (2016–2023) dataset, collected from multiple streaming traffic APIs and distributed under CC BY-NC-SA 4.0 for research/academic use.

## Cleaning and EDA
The executed report must embed the generated `artifacts/quality/before.json`, after-cleaning evidence, and figures. It must include at least five findings supported by actual counts or plots.

## Methodology
The split is time-aware: training through 2021-12-31, validation through 2022-06-30, and test after that date. `End_Time`, derived duration, identifiers, post-event descriptions, and other unavailable-at-start fields are excluded. Imputation and encoding are fit only within the training pipeline.

## Models and tuning
The project compares SGDClassifier, LightGBM, and XGBoost. Default and tuned configurations must be reported from executed artifacts; no values belong in this template.

## Evaluation, XAI, and error analysis
Report accuracy, macro/weighted F1, per-class precision/recall, confusion matrices, reliability limitations, error groups, and SHAP global/local explanations. SHAP may use a documented representative explanation subset, while model training must use the complete eligible training partition.

## Limitations and future work
The dataset can miss days due to collection connectivity. Severity is an impact-on-traffic label, not a direct measure of injuries or causal risk. Future work should evaluate calibration, external temporal generalization, and richer spatial validation.

## References
- Kaggle source: https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents
- Moosavi et al. (2019), “A Countrywide Traffic Accident Dataset.”
- Moosavi et al. (2019), “Accident Risk Prediction based on Heterogeneous Sparse Data: New Dataset and Insights.”
