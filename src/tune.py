from __future__ import annotations
import argparse, json, time
from pathlib import Path
import joblib, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score
from lightgbm import LGBMClassifier
from .config import RANDOM_STATE
from .data_loader import iter_chunks, time_split
from .preprocessing import split_xy, make_preprocessor

def tune(csv,out):
    train_frames=[]; valid_frames=[]
    for df in iter_chunks(csv):
        tr,va,_=time_split(df)
        train_frames.append(df.loc[tr]); valid_frames.append(df.loc[va])
    train=pd.concat(train_frames,ignore_index=True); valid=pd.concat(valid_frames,ignore_index=True)
    Xtr,ytr=split_xy(train); Xva,yva=split_xy(valid); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    candidates=[
        {"learning_rate":0.08,"num_leaves":63,"min_child_samples":30,"class_weight":None},
        {"learning_rate":0.05,"num_leaves":127,"min_child_samples":20,"class_weight":"balanced"},
    ]
    results=[]; best=None
    for i,params in enumerate(candidates):
        started=time.time(); clf=LGBMClassifier(objective="multiclass",num_class=4,n_estimators=300,random_state=RANDOM_STATE,n_jobs=-1,**params)
        model=Pipeline([("prep",make_preprocessor(Xtr.columns)),("clf",clf)]); model.fit(Xtr,ytr); pred=model.predict(Xva); score=f1_score(yva,pred,labels=[1,2,3,4],average="macro")
        row={"candidate":i,"params":params,"validation_macro_f1":float(score),"seconds":time.time()-started}; results.append(row)
        if best is None or score>best[0]: best=(score,model,row)
    joblib.dump(best[1],out/"lightgbm_tuned.joblib")
    manifest={"selection_metric":"validation_macro_f1","validation_period":"2022-01-01 through 2022-06-30","candidates":results,"selected":best[2],"test_used":False}
    (out/"tuning_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8"); print(json.dumps(manifest,indent=2))

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--csv",required=True); ap.add_argument("--out",required=True); a=ap.parse_args(); tune(a.csv,a.out)
