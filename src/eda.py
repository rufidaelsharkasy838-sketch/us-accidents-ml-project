"""Full-file aggregations plus a bounded plotting frame; training is never sampled here."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from .data_loader import iter_chunks

COLS=["Severity","Start_Time","State","Weather_Condition","Temperature(F)","Humidity(%)","Visibility(mi)","Wind_Speed(mph)","Traffic_Signal"]

def run(csv,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); fig=out/"figures"; fig.mkdir(exist_ok=True)
    severity={}; states={}; hours={}; months={}; weather={}; numeric=[]; plot_frames=[]
    for df in iter_chunks(csv,columns=COLS):
        dt=pd.to_datetime(df["Start_Time"],errors="coerce",format="mixed")
        for k,v in df["Severity"].value_counts().items(): severity[str(k)]=severity.get(str(k),0)+int(v)
        for col,target in [("State",states),("Weather_Condition",weather)]:
            for k,v in df[col].value_counts(dropna=False).items(): target[str(k)]=target.get(str(k),0)+int(v)
        for k,v in dt.dt.hour.value_counts(dropna=False).items(): hours[str(k)]=hours.get(str(k),0)+int(v)
        for k,v in dt.dt.month.value_counts(dropna=False).items(): months[str(k)]=months.get(str(k),0)+int(v)
        numeric.append(df[["Severity","Temperature(F)","Humidity(%)","Visibility(mi)","Wind_Speed(mph)"]].describe().to_dict())
        if len(plot_frames)<3: plot_frames.append(df.sample(min(25_000,len(df)),random_state=42))
    sample=pd.concat(plot_frames,ignore_index=True)
    sns.set_theme(style="whitegrid")
    for data,name,title,xlabel in [(severity,"severity_distribution","Severity distribution","Severity"),(states,"accidents_by_state","Accidents by state","State"),(hours,"accidents_by_hour","Accidents by start hour","Hour"),(months,"accidents_by_month","Accidents by month","Month")]:
        s=pd.Series(data,dtype="int64").sort_index(); plt.figure(figsize=(11,5)); s.plot(kind="bar",color="#1479ff"); plt.title(title); plt.xlabel(xlabel); plt.ylabel("Accidents"); plt.tight_layout(); plt.savefig(fig/f"{name}.png",dpi=160); plt.close()
    plt.figure(figsize=(9,6)); sns.boxplot(data=sample,x="Severity",y="Temperature(F)",palette="viridis",hue="Severity",legend=False); plt.title("Temperature by severity (representative plotting frame)"); plt.tight_layout(); plt.savefig(fig/"temperature_by_severity.png",dpi=160); plt.close()
    result={"rows_processed":sum(severity.values()),"severity_counts":severity,"state_counts":states,"hour_counts":hours,"month_counts":months,"top_weather":dict(sorted(weather.items(),key=lambda kv:kv[1],reverse=True)[:20]),"plotting_frame_rows":len(sample),"plotting_frame_note":"bounded representative frame used only for plotting; all count aggregations used the complete file"}
    (out/"eda_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8"); sample.to_parquet(out/"plotting_frame.parquet",index=False); return result

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--csv",required=True); ap.add_argument("--out",required=True); a=ap.parse_args(); print(json.dumps(run(a.csv,a.out),indent=2))
