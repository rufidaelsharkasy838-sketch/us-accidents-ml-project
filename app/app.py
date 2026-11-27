from __future__ import annotations
import json, sys
from pathlib import Path
from datetime import date, time, datetime
import streamlit as st
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.config import MODEL_DIR, TARGET, DATASET_URL
from src.preprocessing import engineer

st.set_page_config(page_title="Accident Intelligence", page_icon="⚠", layout="wide")
st.markdown("""<style>body{background:#f4f7fb}.block-container{padding-top:2rem}.hero{background:#071a2f;color:white;padding:2rem;border-radius:18px}.card{background:white;padding:1.2rem;border-radius:16px;box-shadow:0 5px 24px #102a4315}</style>""",unsafe_allow_html=True)

@st.cache_resource
def load_model():
    files=sorted(MODEL_DIR.glob("*_tuned.joblib")) or sorted(MODEL_DIR.glob("*_default.joblib"));
    if not files: return None
    import joblib; return joblib.load(files[0])

def load_metrics():
    result={}
    for folder in [ROOT/"artifacts/evaluation_tuned",ROOT/"artifacts/evaluation"]:
        if folder.exists(): result.update({x.stem:json.loads(x.read_text()) for x in folder.glob("*.json")})
    return result

st.sidebar.markdown("# ◈ ACCIDENT INTELLIGENCE")
page=st.sidebar.radio("Navigate",["Dashboard","Accident Analytics","Severity Prediction","Model Performance","Explainable AI","About"])
model=load_model(); metrics=load_metrics()

if page=="Dashboard":
    st.markdown('<div class="hero"><h1>US Accidents Severity Intelligence</h1><p>Transparent accident-start severity classification for academic analysis.</p></div>',unsafe_allow_html=True)
    eda_path=ROOT/"artifacts/eda_fixed/eda_summary.json"
    eda=json.loads(eda_path.read_text()) if eda_path.exists() else {}
    total=eda.get("rows_processed",0); sev=eda.get("severity_counts",{}); avg=sum(int(k)*v for k,v in sev.items())/total if total else 0
    best=max((v.get("macro_f1",0),k) for k,v in metrics.items())[0] if metrics else 0
    cols=st.columns(5)
    for c,label,value in zip(cols,["Total accidents","Average severity","States","Features","Best Macro F1"],[f"{total:,}",f"{avg:.2f}",str(len(eda.get("state_counts",{}))),"46",f"{best:.3f}"]): c.metric(label,value)
    st.markdown("This system does not predict future accidents and is not an emergency or official safety assessment.")
elif page=="Severity Prediction":
    st.title("Severity Prediction")
    if model is None: st.warning("No trained model artifact found. Train on the complete eligible partition first.")
    else:
        with st.form("prediction"):
            state=st.selectbox("State",["CA","TX","FL","NY","PA"]); weather=st.text_input("Weather condition","Clear")
            lat=st.number_input("Start latitude",value=34.05); lng=st.number_input("Start longitude",value=-118.25)
            temp=st.number_input("Temperature (F)",value=65.0); humidity=st.number_input("Humidity (%)",value=50.0,min_value=0.0,max_value=100.0)
            start_date=st.date_input("Start date",value=date(2022,1,1)); start_time=st.time_input("Start time",value=time(8,0))
            submit=st.form_submit_button("Predict severity")
        if submit:
            row={"State":state,"Weather_Condition":weather,"Start_Lat":lat,"Start_Lng":lng,"Temperature(F)":temp,"Humidity(%)":humidity,"Start_Time":datetime.combine(start_date,start_time).isoformat()}
            numeric_defaults={"Distance(mi)":0.0,"Wind_Chill(F)":temp,"Pressure(in)":29.9,"Visibility(mi)":10.0,"Wind_Speed(mph)":0.0,"Precipitation(in)":0.0}
            categorical_defaults={"Timezone":"US/Pacific","Wind_Direction":"CALM","Sunrise_Sunset":"Day","Amenity":False,"Bump":False,"Crossing":False,"Give_Way":False,"Junction":False,"No_Exit":False,"Railway":False,"Roundabout":False,"Station":False,"Stop":False,"Traffic_Calming":False,"Traffic_Signal":False,"Traffic_Side":"Right"}
            row.update(numeric_defaults); row.update(categorical_defaults)
            prepared=engineer(pd.DataFrame([row]),include_target=False)
            pred=model.predict(prepared)[0]; st.success(f"Predicted severity: {pred}"); st.caption("Educational model output; not an official safety assessment.")
elif page=="Model Performance":
    st.title("Model Performance")
    if metrics: st.dataframe(pd.DataFrame([{**{"model":k},**{m:v for m,v in x.items() if isinstance(v,(int,float))}} for k,x in metrics.items()]),use_container_width=True)
    else: st.info("Evaluation artifacts are not available yet.")
elif page=="Explainable AI":
    st.title("Explainable AI")
    p=ROOT/"artifacts/explainability/shap_summary_class_2.png"; st.image(str(p)) if p.exists() else st.info("SHAP artifacts will appear after a completed training run.")
    g=ROOT/"artifacts/explainability/shap_global_importance.png"
    if g.exists(): st.image(str(g))
elif page=="Accident Analytics":
    st.title("Accident Analytics")
    import plotly.express as px
    eda=json.loads((ROOT/"artifacts/eda_fixed/eda_summary.json").read_text())
    c1,c2=st.columns(2)
    with c1: st.plotly_chart(px.bar(x=list(eda["severity_counts"].keys()),y=list(eda["severity_counts"].values()),labels={"x":"Severity","y":"Accidents"},title="Severity distribution"),use_container_width=True)
    with c2:
        top=dict(sorted(eda["state_counts"].items(),key=lambda kv:kv[1],reverse=True)[:15]); st.plotly_chart(px.bar(x=list(top.keys()),y=list(top.values()),labels={"x":"State","y":"Accidents"},title="Top states"),use_container_width=True)
elif page=="About":
    st.title("About the Project"); st.write("Source:",DATASET_URL); st.write("Method: leakage-aware preprocessing, three model families, training-only tuning, evaluation, SHAP, and Streamlit inference.")
