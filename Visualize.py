"""
visualize.py — Generate and save all diagnostic & results plots to
results/figures/.

Usage:
    python src/visualize.py
"""

import logging
import os
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import gaussian_kde

logger = logging.getLogger(__name__)

FIGURES_DIR = Path(__file__).resolve().parent.parent / "results" / "figures"

# Style defaults

PALETTE = {
    "S-Learner": "#4C72B0",
    "T-Learner": "#DD8452",
    "X-Learner": "#55A868",
    "treated": "#E84646",
    "control": "#4C72B0",
    "positive": "#2ca02c",
    "negative": "#d62728",
    "neutral": "#7f7f7f",
}


def _save(fig: plt.Figure, name: str, dpi: int = 150) -> str:
    """Save a figure and close it. Returns the file path."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = str(FIGURES_DIR / f"{name}.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", path)
    return path


# 1. Propensity overlap

def plot_propensity_overlap(
    df: pd.DataFrame,
    propensity_col: str = "propensity",
    treatment_col: str = "treatment",
    figsize: tuple = (9, 5),
) -> str:
    """Overlapping histograms of propensity scores by treatment group.

    Parameters
    ----------
    df : pd.DataFrame
    propensity_col : str
    treatment_col : str
    figsize : tuple

    Returns
    -------
    str — path to saved figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    treated = df[df[treatment_col] == 1][propensity_col].values
    control = df[df[treatment_col] == 0][propensity_col].values

    bins = np.linspace(0, 1, 60)
    ax.hist(treated, bins=bins, alpha=0.6, color=PALETTE["treated"], label="Treated",
            density=True)
    ax.hist(control, bins=bins, alpha=0.6, color=PALETTE["control"], label="Control",
            density=True)

    # Rug plots (subsample for speed)
    rng = np.random.default_rng(42)
    sample_t = rng.choice(treated, size=min(500, len(treated)), replace=False)
    sample_c = rng.choice(control, size=min(500, len(control)), replace=False)
    ax.plot(sample_t, np.full_like(sample_t, -0.3), "|", color=PALETTE["treated"],
            alpha=0.4, markersize=5)
    ax.plot(sample_c, np.full_like(sample_c, -0.6), "|", color=PALETTE["control"],
            alpha=0.4, markersize=5)

    ax.set_xlabel("Propensity Score P(T=1|X)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Propensity Score Overlap", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    sns.despine(ax=ax)
    fig.tight_layout()

    return _save(fig, "propensity_overlap")


# 2. CATE distribution

def plot_cate_distribution(
    cate_dict: dict[str, np.ndarray],
    figsize: tuple = (14, 4),
) -> str:
    """Side-by-side CATE histograms with ATE annotation.

    Parameters
    ----------
    cate_dict : dict[str, np.ndarray]
        Keys: model names, values: CATE arrays.

    Returns
    -------
    str — path to saved figure
    """
    n_models = len(cate_dict)
    fig, axes = plt.subplots(1, n_models, figsize=figsize)
    if n_models == 1:
        axes = [axes]

    for ax, (name, cate) in zip(axes, cate_dict.items()):
        color = PALETTE.get(name, "#555555")
        ate = float(cate.mean())

        ax.hist(cate, bins=80, color=color, alpha=0.75, edgecolor="white", linewidth=0.3)
        ax.axvline(ate, color="black", linestyle="--", linewidth=1.8,
                   label=f"ATE = {ate:.4f}")
        ax.set_title(name, fontsize=13, fontweight="bold")
        ax.set_xlabel("CATE", fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.legend(fontsize=10)
        sns.despine(ax=ax)

    fig.suptitle("CATE Distributions by Model", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()

    return _save(fig, "cate_distributions")


# 3. Qini curves

def plot_qini_curves(
    qini_results_dict: dict[str, dict],
    figsize: tuple = (9, 6),
) -> str:
    """Qini uplift curves for all models with random and perfect baselines.

    Parameters
    ----------
    qini_results_dict : dict[str, dict]
        Keys: model names.
        Values: dict with keys 'qini_x', 'qini_y', 'qini_coefficient'.

    Returns
    -------
    str — path to saved figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    for name, res in qini_results_dict.items():
        color = PALETTE.get(name, "#555555")
        qini_x = np.asarray(res["qini_x"])
        qini_y = np.asarray(res["qini_y"])
        coeff = res.get("qini_coefficient", 0.0)
        ax.plot(qini_x, qini_y, color=color, linewidth=2.2,
                label=f"{name}  (Qini={coeff:.4f})")

    # Random baseline: flat line at 0
    ax.axhline(0, color="grey", linestyle="--", linewidth=1.2, label="Random baseline")

    ax.set_xlabel("Fraction of Population Targeted", fontsize=12)
    ax.set_ylabel("Incremental Conversions", fontsize=12)
    ax.set_title("Qini Uplift Curves", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="upper left")
    sns.despine(ax=ax)
    fig.tight_layout()

    return _save(fig, "qini_curves")


# 4. Uplift by decile

def plot_uplift_by_decile(
    decile_df: pd.DataFrame,
    ate: float = 0.0,
    figsize: tuple = (10, 5),
) -> str:
    """Bar chart of actual uplift per decile with ATE reference line.

    Parameters
    ----------
    decile_df : pd.DataFrame
        Output of evaluate.compute_uplift_by_decile.
    ate : float
        Overall ATE for the horizontal reference line.

    Returns
    -------
    str — path to saved figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    colors = [
        PALETTE["positive"] if v >= 0 else PALETTE["negative"]
        for v in decile_df["actual_uplift"]
    ]

    ax.bar(decile_df["decile"], decile_df["actual_uplift"], color=colors,
           edgecolor="white", linewidth=0.5)
    ax.axhline(ate, color="black", linestyle="--", linewidth=1.5,
               label=f"ATE = {ate:.4f}")

    ax.set_xlabel("CATE Decile (1=lowest, 10=highest)", fontsize=12)
    ax.set_ylabel("Actual Uplift  (mean Y|T=1 − mean Y|T=0)", fontsize=12)
    ax.set_title("Actual Uplift by CATE Decile", fontsize=14, fontweight="bold")
    ax.set_xticks(decile_df["decile"])
    ax.legend(fontsize=10)
    sns.despine(ax=ax)
    fig.tight_layout()

    return _save(fig, "uplift_by_decile")


# 5. Placebo test

def plot_placebo_test(
    real_cate: np.ndarray,
    placebo_cates: list[np.ndarray],
    figsize: tuple = (9, 5),
) -> str:
    """Density plot: real CATE spread vs placebo (permuted) near zero.

    Parameters
    ----------
    real_cate : np.ndarray
        Predicted CATE from the fitted model on the real test set.
    placebo_cates : list[np.ndarray]
        List of CATE arrays from permuted-treatment runs.

    Returns
    -------
    str — path to saved figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Real CATE KDE
    kde_real = gaussian_kde(real_cate, bw_method=0.2)
    xs = np.linspace(real_cate.min() * 1.1, real_cate.max() * 1.1, 500)
    ax.fill_between(xs, kde_real(xs), alpha=0.35, color=PALETTE["positive"], label="Real CATE")
    ax.plot(xs, kde_real(xs), color=PALETTE["positive"], linewidth=2)

    # Placebo KDE (average over shuffles)
    placebo_combined = np.concatenate(placebo_cates)
    kde_placebo = gaussian_kde(placebo_combined, bw_method=0.2)
    xs_p = np.linspace(placebo_combined.min() * 1.1, placebo_combined.max() * 1.1, 500)
    ax.fill_between(xs_p, kde_placebo(xs_p), alpha=0.3, color=PALETTE["negative"],
                    label="Placebo CATE (shuffled T)")
    ax.plot(xs_p, kde_placebo(xs_p), color=PALETTE["negative"], linewidth=2)

    ax.axvline(0, color="black", linestyle="--", linewidth=1.2, label="Zero")
    ax.set_xlabel("CATE", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Placebo Test: Real vs Permuted CATE", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    sns.despine(ax=ax)
    fig.tight_layout()

    return _save(fig, "placebo_test")


# 6. ROI sensitivity

def plot_roi_sensitivity(
    sensitivity_df: pd.DataFrame,
    cost_per_treatment: float = 0.5,
    avg_conversion_value: float = 20.0,
    figsize: tuple = (9, 5),
) -> str:
    """Net ROI as a function of cost-per-treatment threshold.

    Parameters
    ----------
    sensitivity_df : pd.DataFrame
        Output of policy.sensitivity_analysis.
    cost_per_treatment : float
        Current cost setting — marks the "current" position.
    avg_conversion_value : float
        Used for annotation only.

    Returns
    -------
    str — path to saved figure
    """
    fig, ax1 = plt.subplots(figsize=figsize)
    ax2 = ax1.twinx()

    ax1.plot(
        sensitivity_df["cost_per_treatment"],
        sensitivity_df["roi"],
        color=PALETTE["S-Learner"],
        linewidth=2.2,
        label="ROI",
    )
    ax2.plot(
        sensitivity_df["cost_per_treatment"],
        sensitivity_df["targeting_rate"] * 100,
        color=PALETTE["T-Learner"],
        linewidth=2.2,
        linestyle="--",
        label="Targeting Rate (%)",
    )

    # Mark current cost
    current_row = sensitivity_df.iloc[
        (sensitivity_df["cost_per_treatment"] - cost_per_treatment).abs().argsort()[:1]
    ]
    if not current_row.empty:
        cx = float(current_row["cost_per_treatment"].iloc[0])
        cy = float(current_row["roi"].iloc[0])
        ax1.scatter([cx], [cy], s=120, color="red", zorder=5, label=f"Current (${cx:.2f})")
        ax1.annotate(
            f" ROI={cy:.2f}",
            xy=(cx, cy),
            xytext=(cx + 0.05, cy),
            fontsize=9,
            color="red",
        )

    ax1.set_xlabel("Cost per Treatment ($)", fontsize=12)
    ax1.set_ylabel("Net ROI", fontsize=12, color=PALETTE["S-Learner"])
    ax2.set_ylabel("Targeting Rate (%)", fontsize=12, color=PALETTE["T-Learner"])
    ax1.set_title("ROI Sensitivity vs Cost-per-Treatment", fontsize=14, fontweight="bold")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=10, loc="upper right")

    sns.despine(ax=ax1)
    fig.tight_layout()

    return _save(fig, "roi_sensitivity")


# For Convenience we cna generate all figures at once


def generate_all_figures(
    test_df: pd.DataFrame,
    cate_dict: dict[str, np.ndarray],
    metrics: dict,
    sensitivity_df: pd.DataFrame,
    real_cate: np.ndarray,
    placebo_cates: list[np.ndarray],
    cost_per_treatment: float = 0.5,
    avg_conversion_value: float = 20.0,
    treatment_col: str = "treatment",
    propensity_col: str = "propensity",
    outcome_col: str = "conversion",
) -> dict[str, str]:
    """Generate and save all 6 canonical figures.

    Returns dict mapping figure name → file path.
    """
    paths = {}

    logger.info("Generating propensity overlap plot…")
    paths["propensity_overlap"] = plot_propensity_overlap(
        test_df, propensity_col, treatment_col
    )

    logger.info("Generating CATE distribution plots…")
    paths["cate_distributions"] = plot_cate_distribution(cate_dict)

    logger.info("Generating Qini curves…")
    qini_input = {
        name: {
            "qini_x": metrics[name]["qini_x"],
            "qini_y": metrics[name]["qini_y"],
            "qini_coefficient": metrics[name]["qini_coefficient"],
        }
        for name in cate_dict
        if name in metrics
    }
    paths["qini_curves"] = plot_qini_curves(qini_input)

    logger.info("Generating uplift-by-decile chart…")
    # Use X-Learner decile table by default
    best_model = "X-Learner" if "X-Learner" in metrics else list(metrics.keys())[0]
    decile_df = pd.DataFrame(metrics[best_model]["decile_table"])
    ate_val = metrics[best_model]["ate"]
    paths["uplift_by_decile"] = plot_uplift_by_decile(decile_df, ate=ate_val)

    logger.info("Generating placebo test plot…")
    paths["placebo_test"] = plot_placebo_test(real_cate, placebo_cates)

    logger.info("Generating ROI sensitivity plot…")
    paths["roi_sensitivity"] = plot_roi_sensitivity(
        sensitivity_df, cost_per_treatment, avg_conversion_value
    )

    return paths


# CLI (Updated for user Desktop setup)

if __name__ == "__main__":
    import json
    import sys

    logging.basicConfig(level=logging.INFO)

    # 1. Point to user Desktop folder
    HOME_DIR = Path.home()
    PROJECT_DIR = HOME_DIR / "Desktop" / "Causal Inference Project"
    DATA_DIR = PROJECT_DIR / "processed_data"
    RESULTS_DIR = PROJECT_DIR / "results"
    
    # Override the FIGURES_DIR so the charts save to user Desktop
    FIGURES_DIR = RESULTS_DIR / "figures"

    train_path = DATA_DIR / "train.parquet"
    test_path = DATA_DIR / "test.parquet"

    if not test_path.exists():
        logger.error(f"Could not find {test_path}. Did the preprocess script finish?")
        sys.exit(1)

    # 2. Hardcode columns to bypass the broken 'preprocess' import
    FEATURE_COLS = [f"f{i}" for i in range(12)]
    TREATMENT_COL = "treatment"

    # 3. Bulletproof imports handling user specific capitalizations
    try:
        from Models import XLearner, train_all_models
    except ModuleNotFoundError:
        from models import XLearner, train_all_models
        
    try:
        from evaluate import compute_qini, compute_uplift_by_decile, run_placebo_test
    except ModuleNotFoundError:
        from Evaluate import compute_qini, compute_uplift_by_decile, run_placebo_test
        
    try:
        from policy import sensitivity_analysis
    except ModuleNotFoundError:
        from Policy import sensitivity_analysis

    logger.info("Loading processed test data…")
    
    # 4. Use Pandas directly
    test_df = pd.read_parquet(test_path)
    train_df = pd.read_parquet(train_path)

    X_train = train_df[FEATURE_COLS].values
    T_train = train_df[TREATMENT_COL].values
    Y_train = train_df["conversion"].values
    prop_train = train_df["propensity"].values
    prop_test = test_df["propensity"].values
    X_test = test_df[FEATURE_COLS].values
    T_test = test_df[TREATMENT_COL].values
    Y_test = test_df["conversion"].values

    # Train models
    fitted_models = train_all_models(X_train, T_train, Y_train, prop_train)

    cate_dict = {}
    for name, model in fitted_models.items():
        prop = prop_test if isinstance(model, XLearner) else None
        cate_dict[name] = model.predict_cate(X_test, propensity=prop)

    # Build minimal metrics dict for visualizations
    metrics = {}
    for name, cate in cate_dict.items():
        tmp_df = test_df.copy()
        tmp_df["cate"] = cate
        qini_coeff, qini_x, qini_y = compute_qini(tmp_df, "cate", "conversion", TREATMENT_COL)
        decile_df = compute_uplift_by_decile(tmp_df, "cate", "conversion", TREATMENT_COL)
        metrics[name] = {
            "ate": float(cate.mean()),
            "qini_coefficient": qini_coeff,
            "qini_x": qini_x.tolist(),
            "qini_y": qini_y.tolist(),
            "decile_table": decile_df.to_dict(orient="records"),
        }

    # Run placebo test
    real_cate = cate_dict["X-Learner"]
    x_model = fitted_models["X-Learner"]
    _, _, placebo_cates = run_placebo_test(X_test, T_test, Y_test, x_model, n_shuffles=3,
                                            propensity_test=prop_test)

    # Run sensitivity sweep
    sens_df = sensitivity_analysis(
        test_df.assign(cate=real_cate),
        "cate",
        np.linspace(0.05, 2.0, 80),
        avg_conversion_value=20.0,
    )

    # Generate all 6 figures
    paths = generate_all_figures(
        test_df,
        cate_dict,
        metrics,
        sens_df,
        real_cate,
        placebo_cates,
    )

    for name, p in paths.items():
        logger.info("Figure saved: %s → %s", name, p)