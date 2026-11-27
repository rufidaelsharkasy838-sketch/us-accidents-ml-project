"""Auditable cleaning and quality profiling; does not silently delete valid records."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from .data_loader import validate_source, iter_chunks
from .config import TARGET, NUMERIC_COLUMNS

def quality_profile(path, chunksize=100_000):
    meta = validate_source(path); rows = 0; missing = {}; severity = {}; duplicates = 0; ranges = {}
    for df in iter_chunks(path, chunksize=chunksize):
        rows += len(df); duplicates += int(df.duplicated().sum())
        for c in df.columns: missing[c] = missing.get(c, 0) + int(df[c].isna().sum())
        if TARGET in df:
            for k,v in df[TARGET].value_counts(dropna=False).items(): severity[str(k)] = severity.get(str(k), 0) + int(v)
        for c in NUMERIC_COLUMNS.intersection(df.columns):
            s = pd.to_numeric(df[c], errors="coerce"); r = ranges.setdefault(c, {"min": None, "max": None, "invalid_numeric": 0})
            r["invalid_numeric"] += int(s.isna().sum() - df[c].isna().sum())
            lo, hi = s.min(), s.max(); r["min"] = float(lo) if pd.notna(lo) and r["min"] is None else r["min"]; r["max"] = float(hi) if pd.notna(hi) and r["max"] is None else r["max"]
    meta.update({"rows": rows, "missing_values": missing, "severity_counts": severity, "within_chunk_duplicates": duplicates, "numeric_ranges": ranges})
    return meta

def run(path, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    before = quality_profile(path)
    (out / "before.json").write_text(json.dumps(before, indent=2), encoding="utf-8")
    policy = {"actions": ["parse Start_Time as UTC-aware datetime", "coerce numeric fields with invalid values to missing", "impute inside the fitted preprocessing pipeline", "drop only exact duplicate rows when a materialized cleaned partition is created", "retain valid outliers and flag them for analysis"], "note": "Global duplicate counts require a stable hash pass; within-chunk count is evidence only."}
    (out / "cleaning_policy.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
    return before

if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--csv", required=True); ap.add_argument("--out", required=True); a=ap.parse_args(); print(json.dumps(run(a.csv,a.out), indent=2))
