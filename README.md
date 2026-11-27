# US Accidents Severity Prediction

An end-to-end, leakage-aware academic machine-learning project for classifying accident severity (1–4) from accident-start information. It is an educational analytics system, not a future-accident predictor, emergency system, or official safety assessment.

## Data provenance
The official source is [Kaggle: US Accidents (2016–2023)](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents). Kaggle describes 7,728,394 records, 46 columns, coverage of 49 US states, and collection from February 2016 through March 2023 using multiple streaming traffic APIs. The dataset is distributed for research/academic use under CC BY-NC-SA 4.0. Cite Moosavi et al. (2019) papers listed on the source page.

Download the original `US_Accidents_March23.csv` into `data/raw/`. Do not download or rename the 500,000-row sampled file. The code checks the filename and reports the observed size/columns before processing.

## Environment
The current sandbox has approximately 39 GB free disk, 6 CPU threads, and approximately 10 GiB available RAM. The CSV is about 3.06 GB, so profiling uses Polars streaming/chunked reads. Full tree-model fitting may need Kaggle Notebooks or Colab; the pipeline is portable and fails loudly when a requested model cannot fit instead of sampling silently.

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# place the original CSV at data/raw/US_Accidents_March23.csv
python -m src.data_cleaning --csv data/raw/US_Accidents_March23.csv --out artifacts/quality
python -m src.train --csv data/raw/US_Accidents_March23.csv --models sgd,lightgbm,xgboost --out models --materialize
python -m src.evaluate --csv data/raw/US_Accidents_March23.csv --models-dir models --out artifacts/evaluation
streamlit run app/app.py
pytest -q
```

Training uses the complete eligible partition. EDA plots and SHAP explanations may use documented representative subsets for computational reasons; this never changes the training partition.

## Leakage policy
`End_Time`, derived duration, identifiers, post-event descriptions, and fields unavailable at accident start are excluded. The exact list is in `config.py` and is printed in preprocessing metadata.

## Project map
See `plan.md`, `TODO.md`, `COMPLIANCE_CHECKLIST.md`, `notebooks/US_Accidents_Complete_Analysis.ipynb`, `src/`, and `app/`. No accuracy or model result is presented until it is generated from the original data and saved as an artifact.
