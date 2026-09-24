"""
app.py — Streamlit dashboard for the Criteo Uplift causal modeling project.

Run with:
    streamlit run app.py
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# Path setup (Updated for user Desktop)

HOME_DIR = Path.home()
ROOT_DIR = HOME_DIR / "Desktop" / "Causal Inference Project"
DATA_DIR = ROOT_DIR / "processed_data"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# Add user project folder to the system path so it can find user scripts
sys.path.insert(0, str(ROOT_DIR))

# Bulletproof Imports (Handles Capitalization)

try:
    from Preprocessing import FEATURE_COLS, TREATMENT_COL
except ModuleNotFoundError:
    from preprocess import FEATURE_COLS, TREATMENT_COL

try:
    from Models import XLearner, train_all_models
except ModuleNotFoundError:
    from models import XLearner, train_all_models

try:
    from Evaluate import (
        bootstrap_ate, compute_qini, compute_uplift_by_decile, 
        run_placebo_test, compute_covariate_balance
    )
except ModuleNotFoundError:
    from evaluate import (
        bootstrap_ate, compute_qini, compute_uplift_by_decile, 
        run_placebo_test, compute_covariate_balance
    )

try:
    from Policy import compute_roi_comparison, sensitivity_analysis
except ModuleNotFoundError:
    from policy import compute_roi_comparison, sensitivity_analysis


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page config

st.set_page_config(
    page_title="Causal Uplift Modeling — Criteo",
    layout="wide",
    page_icon="📈",
    initial_sidebar_state="expanded",
)

# Custom CSS

st.markdown(
    """
<style>
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 12px;
        padding: 20px 24px;
        border: 1px solid #0f3460;
        color: white;
    }
    .metric-card .label {
        font-size: 12px;
        color: #a0aec0;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 6px;
    }
    .metric-card .value {
        font-size: 28px;
        font-weight: 700;
        color: #63b3ed;
    }
    .metric-card .delta {
        font-size: 13px;
        margin-top: 4px;
    }
    .best-badge {
        background: #276749;
        color: #9ae6b4;
        font-size: 11px;
        padding: 2px 8px;
        border-radius: 99px;
        font-weight: 600;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 12px; }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
        font-size: 14px;
        padding: 8px 20px;
    }
    h1 { font-size: 2rem !important; }
    h2 { font-size: 1.4rem !important; }
</style>
""",
    unsafe_allow_html=True,
)

# Data loading (cached)


@st.cache_data(show_spinner="Loading processed data…")
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train and test parquet files."""
    train_path = DATA_DIR / "train.parquet"
    test_path = DATA_DIR / "test.parquet"
    if not test_path.exists():
        st.error("Processed data not found. Run Preprocessing.py first.")
        st.stop()
    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)
    return train_df, test_df

@st.cache_resource(show_spinner="Training models (first run only — may take a few minutes)…")
def load_models(train_hash: str):
    """Train (or reload) all three meta-learners."""
    train_df, _ = load_data()
    X_train = train_df[FEATURE_COLS].values
    T_train = train_df[TREATMENT_COL].values
    Y_train = train_df["conversion"].values
    prop_train = train_df["propensity"].values
    fitted_models = train_all_models(X_train, T_train, Y_train, prop_train)
    return fitted_models

@st.cache_data(show_spinner="Computing CATE predictions…")
def compute_cates(_models_dict, train_shape_str: str) -> dict[str, np.ndarray]:
    """Predict CATE arrays on the test set for all models."""
    _, test_df = load_data()
    X_test = test_df[FEATURE_COLS].values
    prop_test = test_df["propensity"].values

    cate_dict = {}
    for name, model in _models_dict.items():
        prop = prop_test if isinstance(model, XLearner) else None
        cate_dict[name] = model.predict_cate(X_test, propensity=prop)
    return cate_dict

@st.cache_data(show_spinner="Running evaluations…")
def compute_all_metrics(cate_keys: str) -> dict:
    """Run Qini + decile + bootstrap for all models."""
    _, test_df = load_data()
    models = load_models(str(len(test_df)))
    cate_dict = compute_cates(models, str(test_df.shape))

    metrics = {}
    for name, cate in cate_dict.items():
        tmp = test_df.copy()
        tmp["cate"] = cate
        qini_c, qx, qy = compute_qini(tmp, "cate", "conversion", TREATMENT_COL)
        decile_df = compute_uplift_by_decile(tmp, "cate", "conversion", TREATMENT_COL)
        ate, ci_low, ci_high = bootstrap_ate(cate, n_bootstrap=200)
        metrics[name] = {
            "ate": ate,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "qini": qini_c,
            "qini_x": qx,
            "qini_y": qy,
            "decile_df": decile_df,
        }
    return metrics

@st.cache_data(show_spinner="Running placebo test…")
def get_placebo_data(model_name: str, n_shuffles: int = 3) -> tuple:
    """Run placebo test for the selected model."""
    _, test_df = load_data()
    models = load_models(str(len(test_df)))
    cate_dict = compute_cates(models, str(test_df.shape))

    X_test = test_df[FEATURE_COLS].values
    T_test = test_df[TREATMENT_COL].values
    Y_test = test_df["conversion"].values
    prop_test = test_df["propensity"].values

    model = models[model_name]
    prop_arg = prop_test if isinstance(model, XLearner) else None
    mean_ate, std_ate, placebo_cates = run_placebo_test(
        X_test, T_test, Y_test, model, n_shuffles=n_shuffles, propensity_test=prop_arg
    )
    real_cate = cate_dict[model_name]
    return real_cate, placebo_cates, mean_ate, std_ate

# Plotly helpers

COLORS = {
    "S-Learner": "#4C72B0",
    "T-Learner": "#DD8452",
    "X-Learner": "#55A868",
}

def plotly_qini(metrics: dict, highlight: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 0],
            mode="lines", line=dict(color="grey", dash="dash", width=1.5),
            name="Random baseline",
        )
    )
    for name, m in metrics.items():
        width = 3 if name == highlight else 1.8
        fig.add_trace(
            go.Scatter(
                x=m["qini_x"].tolist(),
                y=m["qini_y"].tolist(),
                mode="lines",
                line=dict(color=COLORS.get(name, "#555"), width=width),
                name=f"{name}  (Qini={m['qini']:.4f})",
            )
        )
    fig.update_layout(
        title="Qini Uplift Curves",
        xaxis_title="Fraction Targeted",
        yaxis_title="Incremental Conversions",
        template="plotly_dark",
        height=420,
        legend=dict(orientation="v", x=0.01, y=0.99),
        margin=dict(t=50, b=40),
    )
    return fig

def plotly_cate_hist(cate: np.ndarray, threshold: float, model_name: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=cate,
            nbinsx=100,
            marker_color=COLORS.get(model_name, "#4C72B0"),
            opacity=0.75,
            name="CATE",
        )
    )
    ate = float(cate.mean())
    fig.add_vline(
        x=ate, line_color="white", line_dash="dash", line_width=2,
        annotation_text=f"ATE={ate:.4f}", annotation_position="top right",
    )
    fig.add_vline(
        x=threshold, line_color="#FC8181", line_dash="dot", line_width=2,
        annotation_text=f"Threshold={threshold:.4f}", annotation_position="top left",
    )
    targeting_pct = (cate > threshold).mean() * 100
    fig.update_layout(
        title=f"{model_name} — CATE Distribution",
        xaxis_title="CATE",
        yaxis_title="Count",
        template="plotly_dark",
        height=380,
        margin=dict(t=50, b=40),
    )
    return fig, targeting_pct

def plotly_decile(decile_df: pd.DataFrame, ate: float) -> go.Figure:
    colors = [
        "#48BB78" if v >= 0 else "#FC8181" for v in decile_df["actual_uplift"]
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=decile_df["decile"],
            y=decile_df["actual_uplift"],
            marker_color=colors,
            name="Actual Uplift",
        )
    )
    fig.add_hline(
        y=ate, line_color="white", line_dash="dash", line_width=1.5,
        annotation_text=f"ATE={ate:.4f}",
    )
    fig.update_layout(
        title="Actual Uplift by CATE Decile",
        xaxis_title="Decile (1=lowest CATE, 10=highest)",
        yaxis_title="Actual Uplift",
        template="plotly_dark",
        height=360,
        margin=dict(t=50, b=40),
    )
    return fig

def plotly_propensity_overlap(test_df: pd.DataFrame) -> go.Figure:
    treated = test_df[test_df["treatment"] == 1]["propensity"].values
    control = test_df[test_df["treatment"] == 0]["propensity"].values
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=treated, nbinsx=60, opacity=0.65,
                               marker_color="#FC8181", name="Treated",
                               histnorm="probability density"))
    fig.add_trace(go.Histogram(x=control, nbinsx=60, opacity=0.65,
                               marker_color="#63B3ED", name="Control",
                               histnorm="probability density"))
    fig.update_layout(
        barmode="overlay",
        title="Propensity Score Overlap",
        xaxis_title="P(T=1|X)",
        yaxis_title="Density",
        template="plotly_dark",
        height=380,
        margin=dict(t=50, b=40),
    )
    return fig

def plotly_placebo(real_cate: np.ndarray, placebo_cates: list) -> go.Figure:
    from scipy.stats import gaussian_kde
    fig = go.Figure()

    xs_r = np.linspace(float(real_cate.min()), float(real_cate.max()), 400)
    kde_r = gaussian_kde(real_cate, bw_method=0.2)
    fig.add_trace(
        go.Scatter(x=xs_r, y=kde_r(xs_r), fill="tozeroy",
                   fillcolor="rgba(72,187,120,0.25)",
                   line=dict(color="#48BB78", width=2.5),
                   name="Real CATE")
    )

    placebo_all = np.concatenate(placebo_cates)
    xs_p = np.linspace(float(placebo_all.min()), float(placebo_all.max()), 400)
    kde_p = gaussian_kde(placebo_all, bw_method=0.2)
    fig.add_trace(
        go.Scatter(x=xs_p, y=kde_p(xs_p), fill="tozeroy",
                   fillcolor="rgba(252,129,129,0.25)",
                   line=dict(color="#FC8181", width=2.5),
                   name="Placebo (shuffled T)")
    )
    fig.add_vline(x=0, line_color="white", line_dash="dash", line_width=1.2)
    fig.update_layout(
        title="Placebo Test — Real vs Permuted CATE",
        xaxis_title="CATE",
        yaxis_title="Density",
        template="plotly_dark",
        height=380,
        margin=dict(t=50, b=40),
    )
    return fig

def plotly_roi_sensitivity(
    sensitivity_df: pd.DataFrame, current_cost: float
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sensitivity_df["cost_per_treatment"],
            y=sensitivity_df["roi"],
            mode="lines",
            line=dict(color="#63B3ED", width=2.5),
            name="Net ROI",
            yaxis="y1",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sensitivity_df["cost_per_treatment"],
            y=sensitivity_df["targeting_rate"] * 100,
            mode="lines",
            line=dict(color="#F6AD55", width=2, dash="dash"),
            name="Targeting Rate (%)",
            yaxis="y2",
        )
    )
    row = sensitivity_df.iloc[
        (sensitivity_df["cost_per_treatment"] - current_cost).abs().argsort()[:1]
    ]
    if not row.empty:
        fig.add_trace(
            go.Scatter(
                x=[float(row["cost_per_treatment"].iloc[0])],
                y=[float(row["roi"].iloc[0])],
                mode="markers",
                marker=dict(size=14, color="red", symbol="star"),
                name="Current",
                yaxis="y1",
            )
        )
    fig.update_layout(
        title="ROI Sensitivity vs Cost-per-Treatment",
        xaxis_title="Cost per Treatment ($)",
        yaxis=dict(title="Net ROI", titlefont_color="#63B3ED"),
        yaxis2=dict(
            title="Targeting Rate (%)",
            titlefont_color="#F6AD55",
            overlaying="y",
            side="right",
        ),
        template="plotly_dark",
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=60, b=40),
    )
    return fig

# Metric card


def metric_card(label: str, value: str, delta: str = "", best: bool = False):
    badge = '<span class="best-badge">★ Best</span>' if best else ""
    delta_html = f'<div class="delta" style="color:#9ae6b4">{delta}</div>' if delta else ""
    st.markdown(
        f"""<div class="metric-card">
        <div class="label">{label} {badge}</div>
        <div class="value">{value}</div>
        {delta_html}
        </div>""",
        unsafe_allow_html=True,
    )

# Main app

def main():
    st.title("📈 Causal Uplift Modeling — Criteo v2")
    st.markdown(
        "Estimating **Conditional Average Treatment Effects (CATE)** to optimise "
        "marketing ad targeting. Users are ranked by their predicted uplift — those "
        "who convert *because of* seeing an ad, not just those likely to convert anyway."
    )

    with st.sidebar:
        st.markdown("## ⚙️ Business Parameters")
        cost_per_ad = st.slider(
            "Cost per Ad ($)", min_value=0.10, max_value=2.00,
            value=0.50, step=0.05, format="$%.2f",
        )
        avg_order_value = st.slider(
            "Avg Order Value ($)", min_value=10, max_value=100,
            value=20, step=5, format="$%d",
        )
        model_select = st.selectbox(
            "Select Model", options=["S-Learner", "T-Learner", "X-Learner"],
            index=2,
        )
        st.markdown("---")
        st.markdown("### About")
        st.markdown(
            "**Meta-learners** estimate individual-level causal effects "
            "(CATE) using only observational data, enabling precision targeting."
        )

    threshold = cost_per_ad / avg_order_value

    with st.spinner("Loading data and models…"):
        train_df, test_df = load_data()
        try:
            models = load_models(str(len(train_df)))
            cate_dict = compute_cates(models, str(test_df.shape))
            metrics = compute_all_metrics(str(sorted(cate_dict.keys())))
        except Exception as e:
            st.error(f"Error loading models: {e}")
            st.info("Ensure all previous scripts ran successfully.")
            st.stop()

    best_model_name = max(metrics, key=lambda k: metrics[k]["qini"])
    selected_cate = cate_dict[model_select]
    sel_metrics = metrics[model_select]

    tmp_df = test_df.copy()
    tmp_df["cate"] = selected_cate

    roi_result = compute_roi_comparison(
        tmp_df, "cate", threshold, cost_per_ad, avg_order_value, n_users=1_000_000
    )
    cost_range = np.linspace(0.05, 2.0, 80)
    sens_df = sensitivity_analysis(tmp_df, "cate", cost_range, avg_order_value)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Model Comparison", "🎯 CATE Distribution",
         "🔬 Causal Validation", "💼 Business Impact"]
    )

    with tab1:
        st.markdown("## Model Comparison")
        cols = st.columns(3)
        for i, (name, m) in enumerate(metrics.items()):
            with cols[i]:
                metric_card(
                    label=f"{name} — Qini",
                    value=f"{m['qini']:.4f}",
                    delta=f"ATE={m['ate']:.4f}",
                    best=(name == best_model_name),
                )
        st.markdown("<br>", unsafe_allow_html=True)
        fig_qini = plotly_qini(metrics, highlight=model_select)
        st.plotly_chart(fig_qini, use_container_width=True)

        st.markdown("### Metrics Summary")
        table_rows = []
        for name, m in metrics.items():
            targeting_rate = float((cate_dict[name] > threshold).mean()) * 100
            table_rows.append({
                "Model": name,
                "ATE": f"{m['ate']:.5f}",
                "95% CI": f"[{m['ci_low']:.5f}, {m['ci_high']:.5f}]",
                "Qini Coefficient": f"{m['qini']:.4f}",
                "Targeting Rate (%)": f"{targeting_rate:.1f}%",
                "Best": "★" if name == best_model_name else "",
            })
        st.dataframe(pd.DataFrame(table_rows).set_index("Model"), use_container_width=True)

    with tab2:
        st.markdown(f"## CATE Distribution — {model_select}")
        fig_hist, targeting_pct = plotly_cate_hist(selected_cate, threshold, model_select)
        st.plotly_chart(fig_hist, use_container_width=True)
        st.info(
            f"At cost **${cost_per_ad:.2f}** / order value **${avg_order_value}** → "
            f"threshold = **{threshold:.4f}** |  "
            f"**{targeting_pct:.1f}%** of users would be targeted."
        )
        st.markdown("### Uplift by Decile")
        fig_decile = plotly_decile(sel_metrics["decile_df"], sel_metrics["ate"])
        st.plotly_chart(fig_decile, use_container_width=True)

    with tab3:
        st.markdown("## Causal Validation")
        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("### Propensity Score Overlap")
            fig_prop = plotly_propensity_overlap(test_df)
            st.plotly_chart(fig_prop, use_container_width=True)

        with col_right:
            st.markdown("### Placebo Test")
            with st.spinner("Running placebo test…"):
                try:
                    real_cate, placebo_cates, p_mean, p_std = get_placebo_data(model_select, n_shuffles=3)
                    fig_placebo = plotly_placebo(real_cate, placebo_cates)
                    st.plotly_chart(fig_placebo, use_container_width=True)
                    st.caption(f"Placebo ATE: {p_mean:.5f} ± {p_std:.5f} (should be ≈ 0)")
                except Exception as e:
                    st.warning(f"Placebo test failed: {e}")

        st.markdown("### Covariate Balance")
        balance_df = compute_covariate_balance(test_df, FEATURE_COLS, "treatment")
        def color_balanced(val):
            return "color: #9AE6B4" if val == "✓" else "color: #FC8181"
        styled = balance_df.style.map(color_balanced, subset=["Balanced"])
        st.dataframe(styled, use_container_width=True, height=340)

    with tab4:
        st.markdown("## Business Impact")
        blanket = roi_result["blanket"]
        targeted = roi_result["targeted"]
        delta = roi_result["delta"]

        cols = st.columns(3)
        with cols[0]:
            metric_card("Targeting Rate", f"{targeted['targeting_rate'] * 100:.1f}%", delta=f"vs 100% blanket")
        with cols[1]:
            savings = delta["cost_savings"]
            metric_card("Cost Savings", f"${savings:,.0f}", delta="vs blanket targeting")
        with cols[2]:
            profit_d = delta["profit_delta"]
            sign = "+" if profit_d >= 0 else ""
            metric_card("Net Profit Δ", f"{sign}${profit_d:,.0f}", delta="targeted vs blanket", best=(profit_d > 0))

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### ROI Sensitivity")
        fig_roi = plotly_roi_sensitivity(sens_df, cost_per_ad)
        st.plotly_chart(fig_roi, use_container_width=True)

        st.markdown("### Strategy Comparison (per 1M users)")
        comparison = pd.DataFrame([
            {"Metric": "Users Treated", "Blanket": f"{blanket['n_treated']:,}", "Targeted": f"{targeted['n_treated']:,}", "Δ": f"{targeted['n_treated'] - blanket['n_treated']:,}"},
            {"Metric": "Total Cost", "Blanket": f"${blanket['total_cost']:,.0f}", "Targeted": f"${targeted['total_cost']:,.0f}", "Δ": f"${targeted['total_cost'] - blanket['total_cost']:,.0f}"},
            {"Metric": "Expected Conversions", "Blanket": f"{blanket['expected_conversions']:,.0f}", "Targeted": f"{targeted['expected_conversions']:,.0f}", "Δ": f"{targeted['expected_conversions'] - blanket['expected_conversions']:,.0f}"},
            {"Metric": "Expected Revenue", "Blanket": f"${blanket['expected_revenue']:,.0f}", "Targeted": f"${targeted['expected_revenue']:,.0f}", "Δ": f"${targeted['expected_revenue'] - blanket['expected_revenue']:,.0f}"},
            {"Metric": "Net Profit", "Blanket": f"${blanket['net_profit']:,.0f}", "Targeted": f"${targeted['net_profit']:,.0f}", "Δ": f"${targeted['net_profit'] - blanket['net_profit']:,.0f}"},
            {"Metric": "ROI", "Blanket": f"{blanket['roi']:.2%}", "Targeted": f"{targeted['roi']:.2%}", "Δ": f"{targeted['roi'] - blanket['roi']:.2%}"},
        ])
        st.dataframe(comparison.set_index("Metric"), use_container_width=True)

if __name__ == "__main__":
    main()