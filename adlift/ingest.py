"""Stream the raw Criteo CSV into one validated, typed Parquet file.

Why: the raw file is 3.2 GB of text (13.98M rows). Reading it in 100K-row chunks keeps memory flat,
casting features to float32 and flags to int8 cuts the footprint ~4x, and Parquet lets every later step
read only the columns and rows it needs. Each chunk is validated; bad rows are rejected with a reason and
counted, and the run reconciles rows read = rows written + rows rejected.

Every row gets a stable row_id (its position in the CSV) and a deterministic train/test flag from a hash
of that id, so the split never depends on chunk size, sampling or row order.

    python -m adlift.ingest [--csv data/criteo-research-uplift-v2.1.csv] [--out data/criteo_uplift.parquet]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from adlift.config import (CHUNK_ROWS, EXPECTED_ROWS, FEATURES, FLAGS, PARQUET, RAW_CSV, RESULTS, SEED,
                           TEST_PCT)

SCHEMA = pa.schema([("row_id", pa.int64())] + [(f, pa.float32()) for f in FEATURES]
                   + [(c, pa.int8()) for c in FLAGS] + [("is_test", pa.bool_())])


def _splitmix64(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def is_test(row_id: np.ndarray, seed: int = SEED, test_pct: int = TEST_PCT) -> np.ndarray:
    """Deterministic split: a row is in test iff hash(row_id, seed) % 100 < test_pct."""
    with np.errstate(over="ignore"):
        return (_splitmix64(row_id.astype(np.uint64) ^ np.uint64(seed)) % np.uint64(100)) < np.uint64(test_pct)


def validate(chunk: pd.DataFrame) -> tuple[pd.Series, dict[str, int]]:
    """Boolean 'bad' mask and a count per reason (each row counted once, first reason wins)."""
    rules = {
        "missing_feature": chunk[FEATURES].isna().any(axis=1),
        "non_finite_feature": ~np.isfinite(chunk[FEATURES].to_numpy(dtype="float64", na_value=0.0)).all(axis=1),
        "bad_flag": ~chunk[FLAGS].isin([0, 1]).all(axis=1),
    }
    bad = pd.Series(False, index=chunk.index)
    counts = {}
    for name, mask in rules.items():
        new = mask & ~bad
        if new.any():
            counts[name] = int(new.sum())
        bad |= mask
    return bad, counts


def ingest(csv: Path = RAW_CSV, out: Path = PARQUET, chunk_rows: int = CHUNK_ROWS,
           expected_rows: int | None = EXPECTED_ROWS, quiet: bool = False) -> dict:
    csv, out = Path(csv), Path(out)
    t0 = time.time()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.unlink(missing_ok=True)

    read = written = 0
    rejected: dict[str, int] = {}
    sums = {"treatment": 0, "conversion": 0, "visit": 0, "is_test": 0}
    writer = pq.ParquetWriter(tmp, SCHEMA, compression="zstd")
    try:
        reader = pd.read_csv(csv, chunksize=chunk_rows, dtype="float64")
        for chunk in reader:
            missing = set(FEATURES + FLAGS) - set(chunk.columns)
            if missing:
                raise ValueError(f"{csv}: missing columns {sorted(missing)}")
            row_id = np.arange(read, read + len(chunk), dtype=np.int64)
            read += len(chunk)
            bad, counts = validate(chunk)
            for k, v in counts.items():
                rejected[k] = rejected.get(k, 0) + v
            keep = ~bad.to_numpy()
            good = chunk.loc[keep]
            ids = row_id[keep]
            cols = {"row_id": ids}
            cols.update({f: good[f].to_numpy(np.float32) for f in FEATURES})
            cols.update({c: good[c].to_numpy(np.int8) for c in FLAGS})
            cols["is_test"] = is_test(ids)
            writer.write_table(pa.table(cols, schema=SCHEMA))
            written += len(good)
            for k in ("treatment", "conversion", "visit"):
                sums[k] += int(cols[k].sum())
            sums["is_test"] += int(cols["is_test"].sum())
            if not quiet and (read // chunk_rows) % 20 == 0:
                print(f"  {read:>12,} rows read", flush=True)
    except BaseException:
        writer.close()
        tmp.unlink(missing_ok=True)
        raise
    writer.close()

    n_rej = sum(rejected.values())
    assert read == written + n_rej, "reconciliation broke: read != written + rejected"
    if expected_rows is not None and read != expected_rows:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"expected {expected_rows:,} rows, read {read:,}: wrong or truncated file")
    os.replace(tmp, out)      # atomic: a failed run never leaves a half-written Parquet behind

    report = {
        "source": csv.name,
        "rows_read": read,
        "rows_written": written,
        "rows_rejected": n_rej,
        "reject_reasons": rejected,
        "treatment_share": round(sums["treatment"] / max(written, 1), 6),
        "conversion_rate": round(sums["conversion"] / max(written, 1), 6),
        "visit_rate": round(sums["visit"] / max(written, 1), 6),
        "test_share": round(sums["is_test"] / max(written, 1), 6),
        "chunk_rows": chunk_rows,
        "csv_mb": round(csv.stat().st_size / 2**20, 1),
        "parquet_mb": round(out.stat().st_size / 2**20, 1),
        "seconds": round(time.time() - t0, 1),
    }
    if not quiet:
        print(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=RAW_CSV)
    ap.add_argument("--out", type=Path, default=PARQUET)
    ap.add_argument("--chunk-rows", type=int, default=CHUNK_ROWS)
    ap.add_argument("--no-row-check", action="store_true", help="skip the 13,979,592-row check (other files)")
    a = ap.parse_args()
    rep = ingest(a.csv, a.out, a.chunk_rows, None if a.no_row_check else EXPECTED_ROWS)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "ingest_report.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
