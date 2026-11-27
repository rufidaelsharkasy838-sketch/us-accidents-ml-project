# US Accidents Severity Prediction — Final Academic Report

## Abstract
This report presents a leakage-aware multiclass classification system for accident severity using the complete original US Accidents (2016–2023) dataset. The training partition contains 5,714,344 records and the untouched test partition contains 1,088,848 records.

## Problem and Dataset
The educational task is to classify `Severity` 1–4 from accident-start information. The source contains 7,728,394 rows and 46 columns, covers 49 US states, was collected from multiple traffic APIs, and is distributed under CC BY-NC-SA 4.0. The system is not a future-accident predictor or official safety assessment.

## Data Cleaning and EDA
The full file was processed in chunks. Exact duplicate evidence, missingness, severity frequencies, ranges, and source metadata were saved. Mixed timestamp formats were parsed with `format="mixed"`; missing numeric and categorical values are handled inside the fitted preprocessing pipeline. EDA aggregations used all 7,728,394 rows. A bounded 75,000-row frame was used only for plotting.

### Evidence-based findings
1. Severity 2 is 79.67% of records; Severity 1 is 0.87% and Severity 4 is 2.65%.
2. California is the largest state by records with 1,741,433 (22.53%).
3. The most frequent start hour is 07:00 with 587,472 records.
4. December has the largest monthly count (847,343); July has the smallest (512,335).
5. Fair is the most common weather condition (2,560,802).

## Methodology
A time-aware split was used: training through 2021-12-31, validation through 2022-06-30, and test after that date. `End_Time`, duration/post-event information, IDs, and other unavailable-at-start fields were excluded. Feature engineering creates year, month, weekday, hour, weekend, and rush-hour features.

## Model comparison on untouched test
| Model | Accuracy | Macro F1 | Weighted F1 | Class 1 recall | Class 4 recall |
|---|---:|---:|---:|---:|---:|
| lightgbm_default | 0.9358 | 0.3878 | 0.9131 | 0.0003 | 0.0020 |
| lightgbm_tuned | 0.7590 | 0.4029 | 0.8177 | 0.0014 | 0.6902 |
| sgd_default | 0.9078 | 0.2543 | 0.8892 | 0.0003 | 0.0351 |
| xgboost_default | 0.9368 | 0.4007 | 0.9148 | 0.0004 | 0.0108 |

XGBoost default achieved the highest default Macro F1 (0.4007). LightGBM tuning was performed only with training/validation data. The selected balanced candidate used learning rate 0.05, 127 leaves, and 20 minimum child samples; validation Macro F1 was 0.4152. Its untouched test Macro F1 was 0.4029, the best among evaluated artifacts.

## Error analysis and reliability
The dominant error is minority-class collapse into Severity 2. The final model has strong Severity 2 recall but weak Severity 1 and Severity 4 recall. Accuracy and weighted F1 therefore overstate reliability for rare classes; the application displays Macro F1 and per-class results and should not be used for operational safety decisions.

## Explainable AI
SHAP TreeExplainer was run on a documented 1,000-row representative explanation subset for the selected LightGBM model. The saved artifacts include a multiclass class-2 summary plot and mean absolute global importance across classes. The explanation subset does not replace the full training partition.

## Application and artifacts
The Streamlit app loads the saved tuned model and preprocessing pipeline without retraining. It provides dashboard, prediction, model-performance, XAI, and about pages. Input validation and the educational disclaimer are included.

## Limitations and future work
The source may miss days because of collection connectivity. Severity measures traffic impact, not injuries or causality. Future work should calibrate probabilities, evaluate geographic holdouts, and improve minority-class recall with cost-sensitive modeling and threshold analysis.

## References
- Kaggle, US Accidents (2016–2023): https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents
- Moosavi et al. (2019), A Countrywide Traffic Accident Dataset: https://arxiv.org/abs/1906.05409
- Moosavi et al. (2019), Accident Risk Prediction based on Heterogeneous Sparse Data: https://arxiv.org/abs/1909.09638
