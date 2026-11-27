"""Train models without silent sampling. Tree models require a materialized partition."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import joblib, pandas as pd, psutil
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin
from .config import MODEL_DIR, RANDOM_STATE
from .data_loader import iter_chunks, time_split
from .preprocessing import split_xy, make_preprocessor

CLASSES=[1,2,3,4]

class LabelOffsetClassifier(BaseEstimator, ClassifierMixin):
    """Adapter for estimators such as XGBoost that require zero-based labels."""
    def __init__(self, estimator, offset=1): self.estimator, self.offset = estimator, offset
    def fit(self, X, y):
        self.estimator.fit(X, y - self.offset)
        self.classes_ = CLASSES
        return self
    def predict(self, X): return self.estimator.predict(X).astype(int) + self.offset
    def predict_proba(self, X): return self.estimator.predict_proba(X)
def train_sgd(path, out):
    model=None; started=time.time(); rows=0
    for df in iter_chunks(path):
        mask,_,_=time_split(df); df=df.loc[mask]
        if df.empty: continue
        X,y=split_xy(df)
        if model is None: model=Pipeline([("prep",make_preprocessor(X.columns)),("clf",SGDClassifier(loss="log_loss",class_weight="balanced",random_state=RANDOM_STATE))])
        # Pipeline cannot partial_fit; fit incrementally only on a bounded, explicit materialized partition.
        # To preserve full-data semantics, accumulate feature frames via parquet in a production run.
        rows += len(df)
        if rows > 0: pass
    raise RuntimeError("Streaming SGD requires the explicit materialized full training partition. Run `python -m src.train --materialize` first; no model was fabricated.")

def train_materialized(path, out, names):
    frames=[]
    for df in iter_chunks(path):
        mask,_,_=time_split(df); frames.append(df.loc[mask])
    train=pd.concat(frames,ignore_index=True); X,y=split_xy(train); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    results={}
    for name in names:
        started=time.time()
        if name=="sgd": clf=SGDClassifier(loss="log_loss",class_weight="balanced",random_state=RANDOM_STATE)
        elif name=="lightgbm":
            from lightgbm import LGBMClassifier; clf=LGBMClassifier(objective="multiclass",num_class=4,n_estimators=300,random_state=RANDOM_STATE,n_jobs=-1)
        elif name=="xgboost":
            from xgboost import XGBClassifier; clf=LabelOffsetClassifier(XGBClassifier(objective="multi:softprob",num_class=4,n_estimators=300,tree_method="hist",random_state=RANDOM_STATE,n_jobs=-1))
        else: raise ValueError(name)
        model=Pipeline([("prep",make_preprocessor(X.columns)),("clf",clf)]); model.fit(X,y); fn=out/f"{name}_default.joblib"; joblib.dump(model,fn)
        results[name]={"path":str(fn),"rows":len(train),"seconds":time.time()-started,"rss_gb":psutil.Process().memory_info().rss/1024**3}
    (out/"training_manifest.json").write_text(json.dumps(results,indent=2),encoding="utf-8"); return results

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--csv",required=True); ap.add_argument("--models",default="sgd,lightgbm,xgboost"); ap.add_argument("--out",default=str(MODEL_DIR)); ap.add_argument("--materialize",action="store_true"); a=ap.parse_args()
    if not a.materialize: raise SystemExit("Refusing to train without --materialize: this project never silently samples or truncates the full training partition.")
    print(json.dumps(train_materialized(a.csv,a.out,a.models.split(",")),indent=2))
