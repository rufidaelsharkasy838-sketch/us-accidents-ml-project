from __future__ import annotations
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import LEAKAGE_OR_ID_COLUMNS, TARGET

BASE_NUMERIC = ["Start_Lat","Start_Lng","Distance(mi)","Temperature(F)","Wind_Chill(F)","Humidity(%)","Pressure(in)","Visibility(mi)","Wind_Speed(mph)","Precipitation(in)"]
BASE_CATEGORICAL = ["State","Timezone","Weather_Condition","Wind_Direction","Sunrise_Sunset","Amenity","Bump","Crossing","Give_Way","Junction","No_Exit","Railway","Roundabout","Station","Stop","Traffic_Calming","Traffic_Signal","Traffic_Side"]

def engineer(df: pd.DataFrame, include_target=True):
    x = df.copy()
    dt = pd.to_datetime(x.pop("Start_Time"), errors="coerce", utc=True, format="mixed")
    x["start_year"] = dt.dt.year; x["start_month"] = dt.dt.month; x["start_dayofweek"] = dt.dt.day_of_week; x["start_hour"] = dt.dt.hour
    x["is_weekend"] = (dt.dt.day_of_week >= 5).astype("float")
    x["rush_hour"] = x["start_hour"].isin([7,8,9,16,17,18]).astype("float")
    x = x.drop(columns=[c for c in LEAKAGE_OR_ID_COLUMNS if c in x.columns], errors="ignore")
    if not include_target: x = x.drop(columns=[TARGET], errors="ignore")
    return x

def make_preprocessor(columns):
    numeric = [c for c in BASE_NUMERIC + ["start_year","start_month","start_dayofweek","start_hour","is_weekend","rush_hour"] if c in columns]
    categorical = [c for c in BASE_CATEGORICAL if c in columns]
    return ColumnTransformer([("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric), ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10))]), categorical)], remainder="drop", verbose_feature_names_out=False)

def split_xy(df):
    y = df[TARGET].astype("int8"); X = engineer(df, include_target=False); return X, y
