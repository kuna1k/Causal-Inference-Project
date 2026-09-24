"""
preprocess.py — Data loading, cleaning, propensity scoring, and split generation
for the Criteo Uplift v2 dataset.

Usage:
    python src/preprocess.py [--sample 50000] [--full]
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


# Logging setup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Constants & Paths (Updated for your Desktop)

FEATURE_COLS = [f"f{i}" for i in range(12)]
TREATMENT_COL = "treatment"
OUTCOME_COLS = ["visit", "conversion"]
ALL_COLS = FEATURE_COLS + [TREATMENT_COL] + OUTCOME_COLS

# Safely targets your Desktop on both Windows and Mac
HOME_DIR = Path.home()
PROJECT_DIR = HOME_DIR / "Desktop" / "Causal Inference Project"
DEFAULT_DATA_PATH = PROJECT_DIR / "criteo-research-uplift-v2.1.csv"
RESULTS_DIR = PROJECT_DIR / "results"

# Data loading (RAM-Safe Streaming)

def load_csv_chunked(
    path: str,
    sample_n: Optional[int] = None,
    chunk_size: int = 100_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Efficiently loads and randomly samples data across the ENTIRE file."""
    logger.info("Connecting to data at %s...", path)
    
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find the file at {path}.")

    if sample_n is None:
        logger.warning("Loading full dataset in chunks (This requires significant RAM!)...")
        chunks = []
        reader = pd.read_csv(path, chunksize=chunk_size, low_memory=False)
        for chunk in tqdm(reader, desc="Loading Full Data"):
            chunks.append(chunk)
        return pd.concat(chunks, ignore_index=True)

    # Total Criteo rows = ~13.9M. We calculate the fraction needed to hit sample_n (with a 10% buffer).
    estimated_total_rows = 13_900_000
    fraction_to_keep = min((sample_n / estimated_total_rows) * 1.1, 1.0) 
    
    selected_chunks = []
    reader = pd.read_csv(path, chunksize=chunk_size, low_memory=False)

    for chunk in tqdm(reader, desc="Streaming & Randomly Sampling"):
        # Take a random fraction of this specific chunk
        sampled_chunk = chunk.sample(frac=fraction_to_keep, random_state=random_state)
        selected_chunks.append(sampled_chunk)

    # Combine all the mini-samples
    df = pd.concat(selected_chunks, ignore_index=True)
    
    # Shuffle one last time and enforce the exact sample_n requested
    if len(df) > sample_n:
        df = df.sample(n=sample_n, random_state=random_state).reset_index(drop=True)
        
    logger.info("Successfully randomly sampled %d rows.", len(df))
    
    # Quick sanity check for the logs
    treatment_ratio = df[TREATMENT_COL].mean() * 100
    logger.info("Treatment split check: %.1f%% Treated / %.1f%% Control", treatment_ratio, 100 - treatment_ratio)
    
    return df


# Cleaning & imputation

def impute_missing(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    missing_before = df[feature_cols].isna().sum().sum()
    if missing_before == 0:
        logger.info("No missing values found in features — skipping imputation.")
        return df

    logger.info("Imputing %d missing cells via column medians…", missing_before)
    medians = df[feature_cols].median()
    df[feature_cols] = df[feature_cols].fillna(medians)
    logger.info("Imputation complete.")
    return df

def validate_columns(df: pd.DataFrame) -> None:
    missing = [c for c in ALL_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    logger.info("Column validation passed.")

# Propensity scoring

def compute_propensity_scores(
    df: pd.DataFrame,
    feature_cols: list[str],
    treatment_col: str = TREATMENT_COL,
    random_state: int = 42,
    max_iter: int = 1000,
) -> np.ndarray:
    logger.info("Fitting propensity score model…")
    X = df[feature_cols].values
    T = df[treatment_col].values.astype(int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    lr = LogisticRegression(
        max_iter=max_iter,
        solver="lbfgs",
        random_state=random_state,
        n_jobs=-1,
    )
    lr.fit(X_scaled, T)
    propensity = lr.predict_proba(X_scaled)[:, 1]
    propensity = np.clip(propensity, 0.01, 0.99)

    logger.info(
        "Propensity scores — mean: %.4f, std: %.4f, min: %.4f, max: %.4f",
        propensity.mean(), propensity.std(), propensity.min(), propensity.max(),
    )
    return propensity

# Train / test split

def stratified_split(
    df: pd.DataFrame,
    treatment_col: str = TREATMENT_COL,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("Splitting data (test_size=%.2f, stratify on %s)…", test_size, treatment_col)
    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(splitter.split(df, df[treatment_col]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    logger.info(
        "Train: %d rows (%.1f%% treated) | Test: %d rows (%.1f%% treated)",
        len(train_df), train_df[treatment_col].mean() * 100,
        len(test_df), test_df[treatment_col].mean() * 100,
    )
    return train_df, test_df

# I/O helpers

def save_parquet(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_parquet(path, index=False, engine="pyarrow")
    logger.info("Saved %d rows to %s", len(df), path)

def load_parquet(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path, engine="pyarrow")
    logger.info("Loaded %d rows from %s", len(df), path)
    return df

# Main pipeline

def run_preprocessing(
    data_path: str,
    output_dir: str,
    sample_n: Optional[int] = 500_000,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    
    df = load_csv_chunked(data_path, sample_n=sample_n, random_state=random_state)
    validate_columns(df)

    for col in FEATURE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[TREATMENT_COL] = df[TREATMENT_COL].astype(int)
    for col in OUTCOME_COLS:
        df[col] = df[col].astype(int)

    df = impute_missing(df, FEATURE_COLS)
    
    propensity = compute_propensity_scores(
        df, FEATURE_COLS, TREATMENT_COL, random_state=random_state
    )
    df["propensity"] = propensity

    train_df, test_df = stratified_split(
        df, treatment_col=TREATMENT_COL, random_state=random_state
    )

    os.makedirs(output_dir, exist_ok=True)
    save_parquet(train_df, os.path.join(output_dir, "train.parquet"))
    save_parquet(test_df, os.path.join(output_dir, "test.parquet"))

    logger.info("Preprocessing complete.")
    return train_df, test_df

# CLI

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess Criteo Uplift v2 data.")
    parser.add_argument(
        "--data",
        type=str,
        default=str(DEFAULT_DATA_PATH),
        help="Path to raw Criteo CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_DIR / "processed_data"),
        help="Directory for output parquet files.",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=500_000,
        help="Number of rows to sample (0 = full dataset).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Use the full dataset (overrides --sample).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    sample_n = None if args.full else (args.sample or 500_000)
    run_preprocessing(
        data_path=args.data,
        output_dir=args.output_dir,
        sample_n=sample_n,
        random_state=args.seed,
    )