from __future__ import annotations
import argparse, json
from pathlib import Path

def run(evaluation_dir,out):
    evaluation_dir=Path(evaluation_dir); out=Path(out); out.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    for p in evaluation_dir.glob("*.json"):
        d=json.loads(p.read_text()); report=d.get("classification_report",{}); cm=d.get("confusion_matrix",[])
        rows.append({"model":p.stem,"accuracy":d.get("accuracy"),"macro_f1":d.get("macro_f1"),"weighted_f1":d.get("weighted_f1"),"class_1_recall":report.get("1",{}).get("recall"),"class_4_recall":report.get("4",{}).get("recall"),"confusion_matrix":cm})
    rows.sort(key=lambda x:x.get("macro_f1",0),reverse=True)
    result={"models":rows,"findings":["All models are strongly affected by the target imbalance.","Severity 2 dominates predictions and has high recall.","Severity 1 and 4 have weak recall and are frequently confused with Severity 2; this is the principal reliability limitation.","Macro F1 and per-class recall are more informative than accuracy for this application."]}
    out.write_text(json.dumps(result,indent=2),encoding="utf-8"); return result
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--evaluation-dir",required=True); ap.add_argument("--out",required=True); a=ap.parse_args(); print(json.dumps(run(a.evaluation_dir,a.out),indent=2))
