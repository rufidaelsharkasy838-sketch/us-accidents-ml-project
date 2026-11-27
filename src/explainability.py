from __future__ import annotations
import argparse, json
from pathlib import Path
import joblib, pandas as pd
from .data_loader import iter_chunks
from .preprocessing import split_xy

def explain(model_path, csv_path, out, n_rows=1000):
    import shap, matplotlib.pyplot as plt
    frames=[]; taken=0
    for df in iter_chunks(csv_path):
        if taken>=n_rows: break
        x,_=split_xy(df); frames.append(df.iloc[:min(len(df),n_rows-taken)]); taken+=len(frames[-1])
    raw=pd.concat(frames,ignore_index=True); X,_=split_xy(raw); model=joblib.load(model_path); Xt=model.named_steps["prep"].transform(X)
    import numpy as np
    clf=model.named_steps["clf"]
    if hasattr(Xt, "toarray"): Xt=Xt.toarray()
    Xt=np.asarray(Xt,dtype=np.float32)
    explainer=shap.TreeExplainer(clf); values=explainer(Xt)
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    raw_values=values.values if hasattr(values,"values") else values
    class_index=1 if getattr(raw_values,"ndim",0)==3 else None
    plt.figure()
    shap.summary_plot(raw_values[:,:,class_index] if class_index is not None else raw_values, Xt, show=False, max_display=25)
    plt.tight_layout(); plt.savefig(out/"shap_summary_class_2.png",dpi=160); plt.close()
    import numpy as np
    importance=np.abs(raw_values).mean(axis=(0,2)) if getattr(raw_values,"ndim",0)==3 else np.abs(raw_values).mean(axis=0)
    order=np.argsort(importance)[-25:][::-1]
    plt.figure(figsize=(9,7)); plt.barh(range(len(order)),importance[order][::-1],color="#1479ff"); plt.yticks(range(len(order)),[f"feature_{i}" for i in order[::-1]]); plt.title("Mean absolute SHAP importance across classes"); plt.tight_layout(); plt.savefig(out/"shap_global_importance.png",dpi=160); plt.close()
    (out/"manifest.json").write_text(json.dumps({"model":str(model_path),"rows_explained":len(raw),"purpose":"representative SHAP background/explanation subset only; training remains full partition"},indent=2),encoding="utf-8")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--model",required=True); ap.add_argument("--csv",required=True); ap.add_argument("--out",required=True); a=ap.parse_args(); explain(a.model,a.csv,a.out)
