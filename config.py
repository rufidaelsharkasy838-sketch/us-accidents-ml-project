from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
ARTIFACT_DIR = ROOT / "artifacts"
DATASET_URL = "https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents"
RAW_FILENAME = "US_Accidents_March23.csv"
TARGET = "Severity"
RANDOM_STATE = 42
CHUNK_SIZE = 100_000

# Fields unavailable or unsafe for an accident-start severity prediction.
LEAKAGE_OR_ID_COLUMNS = {
    "ID", "End_Time", "Description", "Number", "Street", "Zipcode",
    "Airport_Code", "Weather_Timestamp", "Turning_Loop", "Civil_Twilight",
    "Nautical_Twilight", "Astronomical_Twilight",
}
TIME_COLUMNS = {"Start_Time"}
NUMERIC_COLUMNS = {
    "Severity", "Start_Lat", "Start_Lng", "End_Lat", "End_Lng", "Distance(mi)",
    "Temperature(F)", "Wind_Chill(F)", "Humidity(%)", "Pressure(in)",
    "Visibility(mi)", "Wind_Speed(mph)", "Precipitation(in)",
}
