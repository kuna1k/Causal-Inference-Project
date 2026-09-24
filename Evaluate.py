"""
evaluate.py — Uplift model evaluation: Qini coefficient, uplift-by-decile,
placebo test, and bootstrap ATE confidence intervals.

Usage:
    python src/evaluate.py
"""

import logging
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

logger = logging.getLogger(__name__)

# Qini curve & coefficient


def compute_qini(
    df: pd.DataFrame,
    cate_col: str,
    outcome_col: str,
    treatment_col: str,
    n_points: int = 100,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute the Qini coefficient and the associated uplift curve.

    The Qini curve plots incremental conversions attributable to treatment
    as a function of the fraction of users targeted (sorted by predicted
    CATE descending).

    At each percentile threshold p ∈ [0, 1]:
        incremental_conversions(p) =
            Σ Y[T=1, top-p] − Σ Y[T=0, top-p] × (N[T=1, top-p] / N[T=0, top-p])

    The Qini coefficient is the normalised area under the uplift curve
    divided by the area under the *perfect* curve (i.e. if we could rank
    users by their true individual treatment effects).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain `cate_col`, `outcome_col`, and `treatment_col`.
    cate_col : str
        Column with predicted CATE scores.
    outcome_col : str
        Binary outcome column.
    treatment_col : str
        Binary treatment indicator column.
    n_points : int
        Number of percentile thresholds at which to evaluate the curve.

    Returns
    -------
    qini_coeff : float
        Area under the model's curve divided by area under perfect curve.
    curve_x : np.ndarray, shape (n_points,)
        Fraction of population targeted at each threshold (0 → 1).
    curve_y : np.ndarray, shape (n_points,)
        Incremental conversions at each threshold.
    """
    df_sorted = df.sort_values(cate_col, ascending=False).reset_index(drop=True)
    n = len(df_sorted)

    Y = df_sorted[outcome_col].values.astype(float)
    T = df_sorted[treatment_col].values.astype(float)

    thresholds = np.linspace(0, 1, n_points)
    curve_y = np.zeros(n_points)

    for i, p in enumerate(thresholds):
        k = max(1, int(np.ceil(p * n)))
        sub_Y = Y[:k]
        sub_T = T[:k]

        n_treated = sub_T.sum()
        n_control = (1 - sub_T).sum()

        conv_treated = (sub_Y * sub_T).sum()
        conv_control = (sub_Y * (1 - sub_T)).sum()

        if n_control == 0:
            # All treated — use raw treated conversions only
            incremental = conv_treated
        else:
            ratio = n_treated / max(n_control, 1e-9)
            incremental = conv_treated - conv_control * ratio

        curve_y[i] = incremental

    curve_x = thresholds

    # Perfect model: users sorted by true Y*T (those who convert under treatment
    # ranked first), used as the reference upper bound.
    # Approximate: Qini coefficient = area(model) / area(perfect)
    # A common normalisation is qini = AUC(model curve) / n_total^2
    model_auc = float(np.trapz(curve_y, curve_x))

    # Upper bound: treat only those who actually convert under treatment
    n_total_treated = T.sum()
    n_total_control = (1 - T).sum()
    if n_total_control == 0:
        qini_coeff = 0.0
    else:
        max_incremental = (
            df_sorted[outcome_col][df_sorted[treatment_col] == 1].sum()
        )
        # Area of perfect curve approximated as triangle up to point (treated_frac, max_incremental)
        treated_frac = n_total_treated / max(n, 1)
        perfect_auc = 0.5 * treated_frac * float(max_incremental)
        if perfect_auc == 0:
            qini_coeff = 0.0
        else:
            qini_coeff = model_auc / perfect_auc

    logger.info(
        "Qini: coeff=%.4f, model AUC=%.1f, curve_y range=[%.2f, %.2f]",
        qini_coeff,
        model_auc,
        curve_y.min(),
        curve_y.max(),
    )
    return qini_coeff, curve_x, curve_y


# Uplift by decile


def compute_uplift_by_decile(
    df: pd.DataFrame,
    cate_col: str,
    outcome_col: str,
    treatment_col: str,
) -> pd.DataFrame:
    """Bin users into 10 deciles by predicted CATE and compute actual uplift.

    Actual uplift per decile:
        uplift_d = mean(Y | T=1, decile=d) − mean(Y | T=0, decile=d)

    Parameters
    ----------
    df : pd.DataFrame
    cate_col : str
    outcome_col : str
    treatment_col : str

    Returns
    -------
    pd.DataFrame with columns:
        decile           — 1 (lowest CATE) … 10 (highest CATE)
        predicted_cate   — mean predicted CATE in decile
        actual_uplift    — mean(Y|T=1) − mean(Y|T=0) in decile
        n_treated        — number of treated units in decile
        n_control        — number of control units in decile
    """
    df_work = df[[cate_col, outcome_col, treatment_col]].copy()
    df_work["decile"] = pd.qcut(df_work[cate_col], q=10, labels=False, duplicates="drop") + 1

    rows = []
    for decile in sorted(df_work["decile"].unique()):
        sub = df_work[df_work["decile"] == decile]
        treated = sub[sub[treatment_col] == 1]
        control = sub[sub[treatment_col] == 0]

        if len(treated) == 0 or len(control) == 0:
            logger.warning("Decile %d has empty treated or control group — skipping.", decile)
            continue

        predicted_cate_mean = float(sub[cate_col].mean())
        mean_y1 = float(treated[outcome_col].mean())
        mean_y0 = float(control[outcome_col].mean())
        actual_uplift = mean_y1 - mean_y0

        rows.append(
            {
                "decile": int(decile),
                "predicted_cate": predicted_cate_mean,
                "actual_uplift": actual_uplift,
                "n_treated": len(treated),
                "n_control": len(control),
            }
        )

    result = pd.DataFrame(rows).sort_values("decile").reset_index(drop=True)
    logger.info("Uplift by decile computed for %d deciles.", len(result))
    return result


# Placebo test


def run_placebo_test(
    X_test: np.ndarray,
    T_test: np.ndarray,
    Y_test: np.ndarray,
    model: object,
    n_shuffles: int = 5,
    propensity_test: Optional[np.ndarray] = None,
) -> Tuple[float, float, list[np.ndarray]]:
    """Validate the model by permuting treatment labels.

    If the model captures genuine causal effects, shuffling T should
    drive the estimated ATE toward zero.

    Parameters
    ----------
    X_test : np.ndarray
    T_test : np.ndarray
    Y_test : np.ndarray
    model : fitted meta-learner (SLearner, TLearner, or XLearner)
    n_shuffles : int
        Number of random permutations to try.
    propensity_test : np.ndarray, optional
        Used for XLearner weighting on each shuffled run.

    Returns
    -------
    mean_ate : float
        Mean ATE across shuffled runs (should be ≈ 0).
    std_ate : float
        Std of ATE across shuffled runs.
    placebo_cates : list[np.ndarray]
        List of CATE arrays, one per shuffle.
    """
    try:
     from Models import XLearner  # local import to avoid circular
    except ModuleNotFoundError:
     from models import XLearner

    rng = np.random.default_rng(42)
    placebo_ates = []
    placebo_cates = []

    for i in tqdm(range(n_shuffles), desc="Placebo shuffles"):
        T_shuffled = rng.permutation(T_test)

        # Re-fit model on shuffled treatment
        model_placebo = model.__class__()
        prop_arg = propensity_test if isinstance(model, XLearner) else None
        model_placebo.fit(X_test, T_shuffled, Y_test, propensity_train=prop_arg)
        cate_placebo = model_placebo.predict_cate(X_test, propensity=prop_arg)

        ate = float(cate_placebo.mean())
        placebo_ates.append(ate)
        placebo_cates.append(cate_placebo)
        logger.info("Placebo shuffle %d — ATE=%.5f", i + 1, ate)

    mean_ate = float(np.mean(placebo_ates))
    std_ate = float(np.std(placebo_ates))
    logger.info("Placebo test — mean ATE=%.5f, std=%.5f", mean_ate, std_ate)
    return mean_ate, std_ate, placebo_cates


# Bootstrap ATE CI


def bootstrap_ate(
    cate_array: np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    random_state: int = 42,
) -> Tuple[float, float, float]:
    """Bootstrap confidence interval for the Average Treatment Effect (ATE).

    Parameters
    ----------
    cate_array : np.ndarray
        Individual CATE estimates (from predict_cate on the test set).
    n_bootstrap : int
        Number of bootstrap resamples.
    ci : float
        Confidence level (e.g. 0.95 for 95% CI).
    random_state : int

    Returns
    -------
    ate : float
        Point estimate (mean of cate_array).
    lower_ci : float
        Lower bound of the CI.
    upper_ci : float
        Upper bound of the CI.
    """
    rng = np.random.default_rng(random_state)
    n = len(cate_array)
    boot_ates = np.empty(n_bootstrap)

    for i in tqdm(range(n_bootstrap), desc="Bootstrap ATE", leave=False):
        sample = rng.choice(cate_array, size=n, replace=True)
        boot_ates[i] = sample.mean()

    alpha = 1.0 - ci
    lower_ci = float(np.percentile(boot_ates, 100 * alpha / 2))
    upper_ci = float(np.percentile(boot_ates, 100 * (1 - alpha / 2)))
    ate = float(cate_array.mean())

    logger.info(
        "Bootstrap ATE: %.5f  [%.1f%% CI: %.5f — %.5f]",
        ate, ci * 100, lower_ci, upper_ci,
    )
    return ate, lower_ci, upper_ci


# Covariate balance


def compute_covariate_balance(
    df: pd.DataFrame,
    feature_cols: list[str],
    treatment_col: str,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Compute covariate balance statistics between treated and control groups.

    Uses a two-sample t-test per feature to assess balance after propensity
    score estimation.

    Parameters
    ----------
    df : pd.DataFrame
    feature_cols : list[str]
    treatment_col : str
    alpha : float
        Significance threshold; features with p > alpha are considered balanced.

    Returns
    -------
    pd.DataFrame with columns:
        Feature | Treated Mean | Control Mean | Std Diff | p-value | Balanced
    """
    rows = []
    treated = df[df[treatment_col] == 1]
    control = df[df[treatment_col] == 0]

    for feat in feature_cols:
        t_vals = treated[feat].dropna().values
        c_vals = control[feat].dropna().values

        t_mean = float(t_vals.mean())
        c_mean = float(c_vals.mean())

        # Standardised mean difference
        pooled_std = np.sqrt((t_vals.var() + c_vals.var()) / 2.0)
        std_diff = (t_mean - c_mean) / max(pooled_std, 1e-9)

        _, p_val = stats.ttest_ind(t_vals, c_vals, equal_var=False)

        rows.append(
            {
                "Feature": feat,
                "Treated Mean": round(t_mean, 4),
                "Control Mean": round(c_mean, 4),
                "Std Diff": round(std_diff, 4),
                "p-value": round(float(p_val), 4),
                "Balanced": "✓" if float(p_val) > alpha else "✗",
            }
        )

    return pd.DataFrame(rows)


# Full evaluation run


def run_full_evaluation(
    test_df: pd.DataFrame,
    cate_predictions: dict[str, np.ndarray],
    feature_cols: list[str],
    treatment_col: str = "treatment",
    outcome_col: str = "conversion",
    propensity_col: str = "propensity",
    output_dir: Optional[str] = None,
) -> dict:
    """Run complete evaluation suite for all models.

    Parameters
    ----------
    test_df : pd.DataFrame
        Test set dataframe.
    cate_predictions : dict[str, np.ndarray]
        Keys are model names, values are CATE arrays for the test set.
    feature_cols : list[str]
    treatment_col : str
    outcome_col : str
    propensity_col : str
    output_dir : str, optional
        If provided, saves metrics.json there.

    Returns
    -------
    dict
        Nested metrics dictionary.
    """
    metrics: dict = {}

    for model_name, cate_arr in cate_predictions.items():
        logger.info("Evaluating %s…", model_name)
        eval_df = test_df.copy()
        eval_df["cate"] = cate_arr

        # --- Qini ---
        qini_coeff, qini_x, qini_y = compute_qini(
            eval_df, "cate", outcome_col, treatment_col
        )

        # --- Decile uplift ---
        decile_df = compute_uplift_by_decile(eval_df, "cate", outcome_col, treatment_col)

        # --- Bootstrap ATE ---
        ate, ci_low, ci_high = bootstrap_ate(cate_arr, n_bootstrap=500)

        metrics[model_name] = {
            "ate": ate,
            "ate_ci_low": ci_low,
            "ate_ci_high": ci_high,
            "qini_coefficient": qini_coeff,
            "qini_x": qini_x.tolist(),
            "qini_y": qini_y.tolist(),
            "decile_table": decile_df.to_dict(orient="records"),
        }

    # --- Covariate balance ---
    balance_df = compute_covariate_balance(test_df, feature_cols, treatment_col)
    metrics["covariate_balance"] = balance_df.to_dict(orient="records")

    if output_dir:
        import json
        os.makedirs(output_dir, exist_ok=True)
        # Serialisable copy (exclude large curve arrays for the JSON)
        metrics_json = {}
        for k, v in metrics.items():
            if isinstance(v, dict):
                metrics_json[k] = {
                    kk: vv for kk, vv in v.items() if kk not in ("qini_x", "qini_y")
                }
            else:
                metrics_json[k] = v

        with open(os.path.join(output_dir, "metrics.json"), "w") as f:
            import json as _json
            _json.dump(metrics_json, f, indent=2)
        logger.info("Saved metrics.json to %s", output_dir)

    return metrics


# CLI (Updated for user Desktop setup)

if __name__ == "__main__":
    import json
    import sys

    logging.basicConfig(level=logging.INFO)

    # 1. Point exactly to user Desktop folder
    HOME_DIR = Path.home()
    PROJECT_DIR = HOME_DIR / "Desktop" / "Causal Inference Project"
    DATA_DIR = PROJECT_DIR / "processed_data"
    RESULTS_DIR = PROJECT_DIR / "results"

    train_path = DATA_DIR / "train.parquet"
    test_path = DATA_DIR / "test.parquet"

    if not test_path.exists():
        logger.error(f"Could not find {test_path}. Did the preprocess script finish?")
        sys.exit(1)

    # 2. Hardcode the columns to bypass the broken 'preprocess' import
    FEATURE_COLS = [f"f{i}" for i in range(12)]
    TREATMENT_COL = "treatment"

    # 3. Import from user specific Models.py file (Handles capitalization)
    try:
        from Models import XLearner, train_all_models
    except ModuleNotFoundError:
        from models import XLearner, train_all_models

    logger.info("Loading processed test data…")
    
    # 4. Use Pandas directly instead of the missing load_parquet function
    test_df = pd.read_parquet(test_path)
    train_df = pd.read_parquet(train_path)

    X_train = train_df[FEATURE_COLS].values
    T_train = train_df[TREATMENT_COL].values
    Y_train = train_df["conversion"].values
    prop_train = train_df["propensity"].values

    X_test = test_df[FEATURE_COLS].values
    T_test = test_df[TREATMENT_COL].values
    Y_test = test_df["conversion"].values
    prop_test = test_df["propensity"].values

    # Train all models 
    fitted_models = train_all_models(X_train, T_train, Y_train, prop_train)

    cate_preds = {}
    for name, model in fitted_models.items():
        prop = prop_test if isinstance(model, XLearner) else None
        cate_preds[name] = model.predict_cate(X_test, propensity=prop)

    # Run the evaluation suite
    metrics = run_full_evaluation(
        test_df,
        cate_preds,
        FEATURE_COLS,
        output_dir=str(RESULTS_DIR),
    )

    for model_name in ["S-Learner", "T-Learner", "X-Learner"]:
        m = metrics[model_name]
        logger.info(
            "%s — ATE=%.5f [%.5f, %.5f], Qini=%.4f",
            model_name,
            m["ate"],
            m["ate_ci_low"],
            m["ate_ci_high"],
            m["qini_coefficient"],
        )