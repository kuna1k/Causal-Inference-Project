"""Paths, schema and tunables in one place (no hard-coded user paths)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("ADLIFT_DATA", ROOT / "data"))
RAW_CSV = DATA_DIR / "criteo-research-uplift-v2.1.csv"      # .csv.gz works too
PARQUET = DATA_DIR / "criteo_uplift.parquet"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

# Criteo Uplift v2.1: 12 anonymized features + 4 binary columns. Published size: 13,979,592 rows.
FEATURES = [f"f{i}" for i in range(12)]
FLAGS = ["treatment", "conversion", "visit", "exposure"]
TREATMENT = "treatment"
OUTCOME = "conversion"
EXPECTED_ROWS = 13_979_592

CHUNK_ROWS = 100_000          # CSV rows per streamed chunk (bounded memory)
SEED = 42
TEST_PCT = 20                 # deterministic hash split on row_id: same rows in test whatever the chunking

XGB_PARAMS = dict(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    random_state=SEED,
    n_jobs=-1,
)
PROPENSITY_FIT_ROWS = 1_000_000   # logistic propensity model is fit on a train subsample (RCT: near-constant)
PROPENSITY_CLIP = (0.01, 0.99)

AOV = 20.0                    # ASSUMED average order value ($): the dataset has no revenue column
