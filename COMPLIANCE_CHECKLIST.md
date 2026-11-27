# Professor requirements compliance checklist

| Requirement | Implementation / evidence | Status |
|---|---|---|
| Real problem, users, objective, measurable criteria | README + notebook introduction; severity metrics include macro F1 and per-class recall | Scaffolded |
| Source, collection, license, limitations | README cites Kaggle description and CC BY-NC-SA 4.0 | Done |
| Shape/types/random records/unique counts | `src/data_cleaning.py` profile command | Implemented |
| Missing values, duplicates, invalid values, outliers | cleaning/profile module with before-after JSON outputs | Implemented |
| Univariate/bivariate/multivariate EDA | notebook and `src/eda.py` planned; no results claimed before run | Pending execution |
| At least 3 evidence-based findings | generated after full EDA; no fabricated findings | Pending execution |
| Leakage-safe preprocessing and split | `src/preprocessing.py`, time-aware split policy | Implemented |
| Three meaningfully different classifiers | SGDClassifier, LightGBM, XGBoost entry points | Implemented |
| Default vs tuned, training-only CV | `src/train.py` tuning mode | Implemented |
| Accuracy, precision, recall, F1, confusion matrix | `src/evaluate.py` | Implemented |
| Error analysis and reliability | `src/evaluate.py` artifact outputs | Implemented |
| SHAP global/local explanations | `src/explainability.py` | Implemented |
| Streamlit application and validation | `app/app.py` with artifact checks | Implemented shell |
| Saved model/pipeline/metadata | `src/train.py` artifact contract | Implemented |
| Notebook, PDF report, README, tests | notebook/report generator/docs/tests | Scaffolded; results pending |

**Important:** training and report statuses remain pending until the original full dataset is present and commands complete successfully.
