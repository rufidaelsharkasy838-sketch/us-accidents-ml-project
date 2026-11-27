from __future__ import annotations
import argparse, json, time
from pathlib import Path
import joblib, pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from .data_loader import iter_chunks, time_split
from .preprocessing import split_xy
from .train import LabelOffsetClassifier  # noqa: F401; required by joblib when loading XGBoost

def evaluate_model(model, path, split="test", chunksize=100_000):
    ys=[]; ps=[]
    for df in iter_chunks(path, chunksize=chunksize):
        tr,va,te=time_split(df); mask={"train":tr,"valid":va,"test":te}[split]
        if not mask.any(): continue
        X,y=split_xy(df.loc[mask]); ys.extend(y.tolist()); ps.extend(model.predict(X).tolist())
    p,r,f,_=precision_recall_fscore_support(ys,ps,labels=[1,2,3,4],zero_division=0)
    return {"split":split,"n":len(ys),"accuracy":accuracy_score(ys,ps),"macro_precision":p.mean(),"macro_recall":r.mean(),"macro_f1":f.mean(),"weighted_f1":precision_recall_fscore_support(ys,ps,average="weighted",zero_division=0)[2],"classification_report":classification_report(ys,ps,labels=[1,2,3,4],output_dict=True,zero_division=0),"confusion_matrix":confusion_matrix(ys,ps,labels=[1,2,3,4]).tolist()}

if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--csv",required=True); ap.add_argument("--models-dir",required=True); ap.add_argument("--out",required=True); a=ap.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    for p in Path(a.models_dir).glob("*.joblib"):
        result=evaluate_model(joblib.load(p),a.csv); (out/(p.stem+".json")).write_text(json.dumps(result,indent=2),encoding="utf-8"); print(p.name,result["macro_f1"])
