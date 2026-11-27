"""Memory-conscious data access for the original US Accidents CSV."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from .config import RAW_FILENAME, TARGET, CHUNK_SIZE

EXPECTED_COLUMNS = 46

def validate_source(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists(): raise FileNotFoundError(p)
    if p.name != RAW_FILENAME:
        raise ValueError(f"Expected original {RAW_FILENAME}; received {p.name}. Refusing to guess or sample.")
    header = pd.read_csv(p, nrows=0)
    result = {"path": str(p), "bytes": p.stat().st_size, "columns": list(header.columns), "n_columns": len(header.columns), "expected_columns": EXPECTED_COLUMNS}
    if TARGET not in header.columns: raise ValueError(f"Missing target {TARGET}")
    return result

def iter_chunks(path: str | Path, columns=None, chunksize: int = CHUNK_SIZE):
    return pd.read_csv(path, usecols=columns, chunksize=chunksize, low_memory=False)

def profile_csv(path: str | Path, out: str | Path, chunksize: int = CHUNK_SIZE) -> dict:
    meta = validate_source(path)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    missing, counts, dtypes = {}, {}, {}
    n = 0
    for chunk in iter_chunks(path, chunksize=chunksize):
        n += len(chunk)
        for c in chunk.columns:
            missing[c] = missing.get(c, 0) + int(chunk[c].isna().sum())
            counts[c] = counts.get(c, 0) + int(chunk[c].nunique(dropna=True))
            dtypes[c] = str(chunk[c].dtype)
    meta.update({"rows": n, "missing_values": missing, "approx_unique_sum": counts, "dtypes": dtypes})
    (out / "source_profile.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta

def time_split(chunk: pd.DataFrame, train_end="2021-12-31", valid_end="2022-06-30"):
    t = pd.to_datetime(chunk["Start_Time"], errors="coerce", utc=True, format="mixed")
    train = t <= pd.Timestamp(train_end, tz="UTC")
    valid = (t > pd.Timestamp(train_end, tz="UTC")) & (t <= pd.Timestamp(valid_end, tz="UTC"))
    test = t > pd.Timestamp(valid_end, tz="UTC")
    return train, valid, test

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", required=True); ap.add_argument("--out", required=True)
    args = ap.parse_args(); print(json.dumps(profile_csv(args.csv, args.out), indent=2))
