from __future__ import annotations
import argparse, os, subprocess
from pathlib import Path
from .config import RAW_DIR, RAW_FILENAME

def main(out=RAW_DIR):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if not os.getenv("KAGGLE_API_TOKEN") and not (Path.home()/".kaggle/kaggle.json").exists():
        raise SystemExit("Kaggle credentials are missing. Configure KAGGLE_API_TOKEN or ~/.kaggle/kaggle.json; never place credentials in source code.")
    subprocess.run(["kaggle","datasets","download","-d","sobhanmoosavi/us-accidents","-p",str(out),"--unzip"],check=True)
    candidates=list(out.glob("*.csv")); original=[p for p in candidates if p.name==RAW_FILENAME]
    if len(original)!=1: raise SystemExit(f"Expected exactly {RAW_FILENAME}; found {[p.name for p in candidates]}")
    print(original[0], original[0].stat().st_size)
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--out",default=str(RAW_DIR)); main(ap.parse_args().out)
