"""Static figures from results/metrics.json (matplotlib, no display needed)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, ACCENT, MUTED = "#1f2933", "#2f4b66", "#9aa5b1"
COLORS = {"S-Learner": MUTED, "T-Learner": "#7b8794", "X-Learner": ACCENT}


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)


def qini(out: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, r in out["learners"].items():
        c = r["qini_curve"]
        ax.plot(c["frac"], c["incremental"], color=COLORS[name], lw=2 if name == "X-Learner" else 1.3,
                label=f"{name} (Qini {r['qini']['coefficient']:.3f})")
    for name, r in out.get("baselines", {}).items():
        c = r["qini_curve"]
        ax.plot(c["frac"], c["incremental"], color="#c47f2c", lw=1.3, ls=":",
                label=f"{name}, ignores treatment (Qini {r['qini']['coefficient']:.3f})")
    total = out["learners"]["X-Learner"]["qini"]["incremental_total"]
    ax.plot([0, 1], [0, total], ls="--", color=INK, lw=1, label="Random targeting")
    ax.set_xlabel("Share of users targeted (ranked by predicted effect)")
    ax.set_ylabel("Incremental conversions (test set)")
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Qini curves, held-out users")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def deciles(out: dict, path: Path, learner: str = "X-Learner") -> None:
    d = out["learners"][learner]["deciles"]
    x = np.array([r["decile"] for r in d])
    up = np.array([r["uplift"] for r in d]) * 100
    lo = up - np.array([r["ci_low"] for r in d]) * 100
    hi = np.array([r["ci_high"] for r in d]) * 100 - up
    pred = np.array([r["predicted_cate"] for r in d]) * 100
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.bar(x, up, color=ACCENT, width=0.7, label="Observed uplift (95% CI)")
    ax.errorbar(x, up, yerr=[lo, hi], fmt="none", ecolor=INK, capsize=3, lw=1)
    ax.plot(x, pred, "o", color=MUTED, label="Mean predicted effect")
    ax.axhline(out["observed_ate_test"]["ate"] * 100, ls="--", color=INK, lw=1, label="Average effect (all users)")
    ax.set_xticks(x)
    ax.set_xlabel("Decile of predicted effect (1 = highest)")
    ax.set_ylabel("Conversion uplift (percentage points)")
    ax.legend(frameon=False, fontsize=8)
    _style(ax, f"{learner}: observed uplift by decile")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def balance(out: dict, path: Path) -> None:
    b = out["balance_smd"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.barh([r["feature"] for r in b], [r["smd"] for r in b], color=ACCENT)
    for v in (-0.1, 0.1):
        ax.axvline(v, ls="--", color=INK, lw=1)
    ax.set_xlabel("Standardized mean difference, treated vs. control (|SMD| < 0.1 = balanced)")
    _style(ax, "Covariate balance")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def placebo(out: dict, path: Path) -> None:
    real = out["learners"]["X-Learner"]["qini"]["coefficient"]
    plac = [p["qini"] for p in out["placebo_x_learner"]]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    labels = ["X-Learner"] + [f"Placebo {i + 1}" for i in range(len(plac))]
    ax.bar(labels, [real] + plac, color=[ACCENT] + [MUTED] * len(plac))
    ax.axhline(0, color=INK, lw=1)
    ax.set_ylabel("Qini coefficient (test set)")
    _style(ax, "Placebo: treatment labels shuffled before training")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_all(out: dict, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    qini(out, folder / "qini_curves.png")
    deciles(out, folder / "uplift_by_decile.png")
    balance(out, folder / "covariate_balance.png")
    if out.get("placebo_x_learner"):
        placebo(out, folder / "placebo.png")
