"""
policy.py — Business-policy layer: optimal targeting threshold, ROI comparison,
and sensitivity analysis for cost-vs-revenue trade-offs.

Usage:
    python src/policy.py
"""

import logging
import os
import sys
from pathlib import Path
from typing import Union, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# Optimal threshold


def compute_optimal_threshold(
    cate_array: np.ndarray,
    cost_per_treatment: float,
    avg_conversion_value: float,
) -> dict:
    """Compute the CATE threshold above which treating is economically rational.

    The break-even condition is:
        CATE × avg_conversion_value ≥ cost_per_treatment
    ⟹  threshold = cost_per_treatment / avg_conversion_value

    Parameters
    ----------
    cate_array : np.ndarray
        Predicted CATE scores for the population.
    cost_per_treatment : float
        Cost of showing one ad / sending one campaign ($).
    avg_conversion_value : float
        Average revenue per conversion ($).

    Returns
    -------
    dict with keys:
        threshold        — cost_per_treatment / avg_conversion_value
        targeting_rate   — fraction of population above threshold
        expected_roi     — (revenue − cost) / cost for targeted population
    """
    if avg_conversion_value <= 0:
        raise ValueError("avg_conversion_value must be positive.")
    if cost_per_treatment < 0:
        raise ValueError("cost_per_treatment must be non-negative.")

    threshold = cost_per_treatment / avg_conversion_value
    targeting_rate = float((cate_array > threshold).mean())

    # Expected revenue lift per treated user above threshold
    targeted_cate = cate_array[cate_array > threshold]
    if len(targeted_cate) == 0:
        expected_roi = 0.0
    else:
        expected_revenue_per_user = float(targeted_cate.mean()) * avg_conversion_value
        expected_roi = (expected_revenue_per_user - cost_per_treatment) / max(
            cost_per_treatment, 1e-9
        )

    result = {
        "threshold": round(threshold, 6),
        "targeting_rate": round(targeting_rate, 4),
        "expected_roi": round(expected_roi, 4),
    }
    logger.info(
        "Optimal threshold=%.4f | targeting_rate=%.2f%% | expected_roi=%.2f%%",
        result["threshold"],
        result["targeting_rate"] * 100,
        result["expected_roi"] * 100,
    )
    return result


# ROI comparison: blanket vs targeted


def compute_roi_comparison(
    df_test: pd.DataFrame,
    cate_col: str,
    threshold: float,
    cost_per_treatment: float,
    avg_conversion_value: float,
    n_users: int = 1_000_000,
) -> dict:
    """Compare blanket targeting against CATE-based targeted strategy.

    Both strategies are scaled to n_users for interpretability.

    Parameters
    ----------
    df_test : pd.DataFrame
        Test set with cate_col column.
    cate_col : str
        Column containing CATE predictions.
    threshold : float
        CATE threshold above which to treat a user.
    cost_per_treatment : float
        Ad delivery cost per user.
    avg_conversion_value : float
        Revenue per conversion.
    n_users : int
        Hypothetical population size to scale results.

    Returns
    -------
    dict with keys:
        blanket  — metrics for blanket targeting
        targeted — metrics for threshold-based targeting
        delta    — difference (targeted − blanket)
    """
    cate_vals = df_test[cate_col].values

    # Population-level averages 
    avg_cate_all = float(cate_vals.mean())
    mask_above = cate_vals > threshold
    targeting_rate = float(mask_above.mean())
    avg_cate_targeted = float(cate_vals[mask_above].mean()) if mask_above.any() else 0.0

    # Blanket strategy 
    blanket_n_treated = n_users
    blanket_total_cost = blanket_n_treated * cost_per_treatment
    blanket_expected_conversions = avg_cate_all * n_users
    blanket_expected_revenue = blanket_expected_conversions * avg_conversion_value
    blanket_net_profit = blanket_expected_revenue - blanket_total_cost

    # Targeted strategy 
    targeted_n_treated = int(n_users * targeting_rate)
    targeted_total_cost = targeted_n_treated * cost_per_treatment
    targeted_expected_conversions = avg_cate_targeted * targeted_n_treated
    targeted_expected_revenue = targeted_expected_conversions * avg_conversion_value
    targeted_net_profit = targeted_expected_revenue - targeted_total_cost

    # Deltas 
    delta_cost = targeted_total_cost - blanket_total_cost
    delta_conversions = targeted_expected_conversions - blanket_expected_conversions
    delta_profit = targeted_net_profit - blanket_net_profit

    result = {
        "blanket": {
            "n_treated": blanket_n_treated,
            "total_cost": round(blanket_total_cost, 2),
            "expected_conversions": round(blanket_expected_conversions, 1),
            "expected_revenue": round(blanket_expected_revenue, 2),
            "net_profit": round(blanket_net_profit, 2),
            "roi": round(
                (blanket_net_profit / max(blanket_total_cost, 1e-9)), 4
            ),
        },
        "targeted": {
            "n_treated": targeted_n_treated,
            "targeting_rate": round(targeting_rate, 4),
            "total_cost": round(targeted_total_cost, 2),
            "expected_conversions": round(targeted_expected_conversions, 1),
            "expected_revenue": round(targeted_expected_revenue, 2),
            "net_profit": round(targeted_net_profit, 2),
            "roi": round(
                (targeted_net_profit / max(targeted_total_cost, 1e-9)), 4
            ),
        },
        "delta": {
            "cost_savings": round(-delta_cost, 2),
            "conversion_delta": round(delta_conversions, 1),
            "profit_delta": round(delta_profit, 2),
        },
    }

    logger.info(
        "ROI comparison — Blanket profit: $%.0f | Targeted profit: $%.0f | Delta: $%.0f",
        blanket_net_profit,
        targeted_net_profit,
        delta_profit,
    )
    return result


# Sensitivity analysis


def sensitivity_analysis(
    df_test: pd.DataFrame,
    cate_col: str,
    cost_range: Union[np.ndarray, list],
    avg_conversion_value: float,
    n_users: int = 1_000_000,
) -> pd.DataFrame:
    """Compute targeting rate and net ROI across a range of treatment costs.

    Parameters
    ----------
    df_test : pd.DataFrame
    cate_col : str
    cost_range : array-like
        Array of cost_per_treatment values to evaluate.
    avg_conversion_value : float
    n_users : int

    Returns
    -------
    pd.DataFrame with columns:
        cost_per_treatment, threshold, targeting_rate, net_profit, roi
    """
    cate_vals = df_test[cate_col].values
    rows = []

    for cost in cost_range:
        threshold = cost / max(avg_conversion_value, 1e-9)
        mask = cate_vals > threshold
        targeting_rate = float(mask.mean())

        if mask.any():
            avg_cate = float(cate_vals[mask].mean())
        else:
            avg_cate = 0.0

        n_treated = int(n_users * targeting_rate)
        total_cost = n_treated * cost
        expected_revenue = avg_cate * n_treated * avg_conversion_value
        net_profit = expected_revenue - total_cost
        roi = net_profit / max(total_cost, 1e-9)

        rows.append(
            {
                "cost_per_treatment": round(float(cost), 4),
                "threshold": round(float(threshold), 6),
                "targeting_rate": round(targeting_rate, 4),
                "net_profit": round(net_profit, 2),
                "roi": round(roi, 4),
            }
        )

    result_df = pd.DataFrame(rows)
    logger.info(
        "Sensitivity analysis: %d cost points evaluated, net_profit range [$%.0f, $%.0f]",
        len(result_df),
        result_df["net_profit"].min(),
        result_df["net_profit"].max(),
    )
    return result_df


# Convenience wrapper


def run_policy_analysis(
    df_test: pd.DataFrame,
    cate_col: str,
    cost_per_treatment: float = 0.50,
    avg_conversion_value: float = 20.0,
    n_users: int = 1_000_000,
    output_dir: Optional[str] = None,
) -> dict:
    """Run the full policy analysis and optionally persist results.

    Parameters
    ----------
    df_test : pd.DataFrame
    cate_col : str
    cost_per_treatment : float
    avg_conversion_value : float
    n_users : int
    output_dir : str, optional

    Returns
    -------
    dict with keys: threshold_info, roi_comparison, sensitivity_df
    """
    cate_array = df_test[cate_col].values

    threshold_info = compute_optimal_threshold(
        cate_array, cost_per_treatment, avg_conversion_value
    )

    roi_comparison = compute_roi_comparison(
        df_test,
        cate_col,
        threshold=threshold_info["threshold"],
        cost_per_treatment=cost_per_treatment,
        avg_conversion_value=avg_conversion_value,
        n_users=n_users,
    )

    cost_range = np.linspace(0.05, 2.0, 80)
    sensitivity_df = sensitivity_analysis(
        df_test, cate_col, cost_range, avg_conversion_value, n_users
    )

    result = {
        "threshold_info": threshold_info,
        "roi_comparison": roi_comparison,
        "sensitivity_df": sensitivity_df,
    }

    if output_dir:
        import json

        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "policy_results.json"), "w") as f:
            json.dump(
                {"threshold_info": threshold_info, "roi_comparison": roi_comparison},
                f,
                indent=2,
            )
        sensitivity_df.to_parquet(
            os.path.join(output_dir, "sensitivity.parquet"), index=False
        )
        logger.info("Policy results saved to %s", output_dir)

    return result


# Allow Optional import without crashing
from typing import Optional  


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
    prop_test = test_df["propensity"].values

    # Train all models
    fitted_models = train_all_models(X_train, T_train, Y_train, prop_train)

    # Use X-Learner CATE for policy analysis
    x_model = fitted_models["X-Learner"]
    cate_arr = x_model.predict_cate(test_df[FEATURE_COLS].values, propensity=prop_test)
    test_df["cate_xlearner"] = cate_arr

    # Run the business policy logic
    results = run_policy_analysis(
        test_df,
        cate_col="cate_xlearner",
        cost_per_treatment=0.50,     # Assuming serving the ad costs $0.50
        avg_conversion_value=20.0,   # Assuming a purchase nets $20 in revenue
        output_dir=str(RESULTS_DIR),
    )

    logger.info("Optimal threshold: %.4f", results["threshold_info"]["threshold"])
    logger.info(
        "Profit delta (targeted vs blanket): $%.0f",
        results["roi_comparison"]["delta"]["profit_delta"],
    )
