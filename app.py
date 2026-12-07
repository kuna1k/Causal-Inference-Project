"""Streamlit dashboard over results/metrics.json (read-only: nothing is retrained here).

    streamlit run app.py
"""
from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from adlift.config import AOV, RESULTS

ACCENT, INK, MUTED = "#2f4b66", "#1f2933", "#9aa5b1"

st.set_page_config(page_title="Ad Lift: who does the ad work for?", layout="wide")
path = RESULTS / "metrics.json"
if not path.exists():
    st.error("results/metrics.json not found. Run: python -m adlift.ingest && python -m adlift.pipeline")
    st.stop()
m = json.loads(path.read_text())
ingest = json.loads((RESULTS / "ingest_report.json").read_text()) if (RESULTS / "ingest_report.json").exists() else {}

learner = st.sidebar.selectbox("Learner", list(m["learners"]), index=list(m["learners"]).index("X-Learner"))
r, o = m["learners"][learner], m["observed_ate_test"]

st.title("Ad Lift: who does the ad work for?")
st.caption(f"Criteo Uplift v2.1 randomized ad test. Trained on {m['data']['train_rows']:,} users, "
           f"evaluated on {m['data']['test_rows']:,} held-out users. Every number below is an observed outcome "
           f"on the held-out users.")

c = st.columns(5)
c[0].metric("Average effect (all users)", f"{o['ate'] * 100:.3f} pp",
            f"95% CI {o['ci_low'] * 100:.3f} to {o['ci_high'] * 100:.3f}", delta_color="off")
c[1].metric("Top-decile effect", f"{r['top_decile_uplift'] * 100:.3f} pp", f"z = {r['top_decile_z']:.1f}",
            delta_color="off")
c[2].metric("Lift vs. average", f"{r['lift_ratio_top_decile']:.1f}x")
c[3].metric("Incremental conversions in top 10%", f"{r['share_incremental_top10'] * 100:.0f}%")
c[4].metric("Qini coefficient", f"{r['qini']['coefficient']:.3f}")

st.subheader("Qini curves")
fig = go.Figure()
for name, lr in m["learners"].items():
    fig.add_scatter(x=lr["qini_curve"]["frac"], y=lr["qini_curve"]["incremental"], name=name,
                    line=dict(color=ACCENT if name == learner else MUTED, width=3 if name == learner else 1.5))
fig.add_scatter(x=[0, 1], y=[0, r["qini"]["incremental_total"]], name="Random",
                line=dict(color=INK, dash="dash"))
fig.update_layout(template="simple_white", height=380, xaxis_title="Share of users targeted",
                  yaxis_title="Incremental conversions", margin=dict(t=10))
st.plotly_chart(fig, width="stretch")

st.subheader("Observed uplift by decile of predicted effect")
d = pd.DataFrame(r["deciles"])
fig = go.Figure()
fig.add_bar(x=d["decile"], y=d["uplift"] * 100, marker_color=ACCENT, name="Observed uplift",
            error_y=dict(type="data", symmetric=False, array=(d["ci_high"] - d["uplift"]) * 100,
                         arrayminus=(d["uplift"] - d["ci_low"]) * 100, color=INK))
fig.add_scatter(x=d["decile"], y=d["predicted_cate"] * 100, mode="markers", marker_color=MUTED,
                name="Predicted")
fig.update_layout(template="simple_white", height=360, xaxis_title="Decile (1 = highest predicted effect)",
                  yaxis_title="Percentage points", margin=dict(t=10))
st.plotly_chart(fig, width="stretch")
show = d[["decile", "n", "n_treated", "n_control", "predicted_cate", "uplift", "ci_low", "ci_high", "z"]].copy()
show["value_per_impression_usd"] = d["uplift"] * AOV
st.dataframe(show.style.format({"predicted_cate": "{:.5f}", "uplift": "{:.5f}", "ci_low": "{:.5f}",
                                "ci_high": "{:.5f}", "z": "{:.1f}", "value_per_impression_usd": "{:.4f}"}),
             width="stretch", hide_index=True)
st.caption(f"Value per impression = observed uplift x ${AOV:.0f} average order value. The order value is an "
           "assumption: the dataset has no revenue. Show the ad where it costs less than this.")

st.subheader("Checks")
cc = st.columns(2)
bal = pd.DataFrame(m["balance_smd"])
cc[0].markdown(f"**Covariate balance:** max |SMD| = {bal['smd'].abs().max():.3f} (balanced below 0.1)")
cc[0].dataframe(bal, width="stretch", hide_index=True)
plac = pd.DataFrame(m["placebo_x_learner"])
cc[1].markdown("**Placebo** (treatment shuffled before training, X-learner): Qini "
               f"{', '.join(f'{q:.3f}' for q in plac['qini'])} vs. "
               f"{m['learners']['X-Learner']['qini']['coefficient']:.3f} with the real labels")
cc[1].dataframe(plac, width="stretch", hide_index=True)
if ingest:
    cc[1].markdown(f"**Ingest:** {ingest['rows_read']:,} rows read, {ingest['rows_written']:,} written, "
                   f"{ingest['rows_rejected']:,} rejected; {ingest['csv_mb']:,.0f} MB CSV to "
                   f"{ingest['parquet_mb']:,.0f} MB Parquet in {ingest['seconds']:.0f} s")
