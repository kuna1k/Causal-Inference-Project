"""Evaluation on held-out users, from observed outcomes (never from the model's own predictions).

    ate            difference in mean conversion, treated - control, Welch SE and 95% CI
    bootstrap_ate  nonparametric bootstrap of that difference. Resampling n users with replacement from a
                   binary arm is exactly Binomial(n, p_hat) conversions, so B draws cost nothing at 2.8M users
    deciles        users ranked by predicted CATE into 10 equal groups (1 = highest); observed uplift per group
                   with its 95% CI, next to the mean prediction (calibration)
    qini           incremental conversions when targeting the top fraction of users (Radcliffe):
                     Q(k) = Y_t(k) - Y_c(k) * N_t(k) / N_c(k)
                   coefficient = (area under model curve - area under random line)
                               / (area under perfect curve - area under random line)
                   with the perfect curve ranking treated converters first and control converters last
                   (the same normalization as scikit-uplift's qini_auc_score): 0 = random, 1 = perfect
    smd            standardized mean difference per feature (|SMD| < 0.1 = balanced). t-tests are not used:
                   at millions of rows they flag differences far too small to matter
"""
from __future__ import annotations

import numpy as np
import pandas as pd

Z95 = 1.959964


def ate(y: np.ndarray, t: np.ndarray) -> dict:
    t = t.astype(bool)
    n1, n0 = int(t.sum()), int((~t).sum())
    p1, p0 = float(y[t].mean()), float(y[~t].mean())
    se = float(np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0))
    d = p1 - p0
    return {"ate": d, "se": se, "ci_low": d - Z95 * se, "ci_high": d + Z95 * se, "z": d / se if se else 0.0,
            "n_treated": n1, "n_control": n0, "conv_treated": p1, "conv_control": p0}


def bootstrap_ate(y: np.ndarray, t: np.ndarray, B: int = 10_000, seed: int = 0) -> dict:
    t = t.astype(bool)
    n1, n0 = int(t.sum()), int((~t).sum())
    p1, p0 = float(y[t].mean()), float(y[~t].mean())
    rng = np.random.default_rng(seed)
    d = rng.binomial(n1, p1, B) / n1 - rng.binomial(n0, p0, B) / n0
    return {"B": B, "ci_low": float(np.percentile(d, 2.5)), "ci_high": float(np.percentile(d, 97.5)),
            "excludes_zero": bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0)}


def _rank(score: np.ndarray, seed: int = 0) -> np.ndarray:
    """Order by score descending, ties broken at random (many users share a predicted CATE)."""
    rng = np.random.default_rng(seed)
    return np.lexsort((rng.random(len(score)), -np.asarray(score, dtype=np.float64)))


def deciles(score: np.ndarray, y: np.ndarray, t: np.ndarray, k: int = 10, seed: int = 0) -> pd.DataFrame:
    order = _rank(score, seed)
    group = np.empty(len(score), dtype=np.int16)
    group[order] = (np.arange(len(score)) * k // len(score)) + 1      # 1 = highest predicted CATE
    rows = []
    for d in range(1, k + 1):
        m = group == d
        a = ate(y[m], t[m])
        rows.append({"decile": d, "n": int(m.sum()), "n_treated": a["n_treated"], "n_control": a["n_control"],
                     "predicted_cate": float(np.mean(score[m])), "conv_treated": a["conv_treated"],
                     "conv_control": a["conv_control"], "uplift": a["ate"], "se": a["se"],
                     "ci_low": a["ci_low"], "ci_high": a["ci_high"], "z": a["z"]})
    return pd.DataFrame(rows)


def top_share(dec: pd.DataFrame, overall_ate: float, top: int) -> float:
    """Share of all incremental conversions held by the top `top` deciles: sum(n_d * uplift_d) / (N * ATE)."""
    d = dec.sort_values("decile").head(top)
    return float((d["n"] * d["uplift"]).sum() / (dec["n"].sum() * overall_ate))


def qini_curve(score: np.ndarray, y: np.ndarray, t: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """x = users targeted (0..n), q = incremental conversions among them."""
    o = _rank(score, seed)
    ys, ts = y[o].astype(np.float64), t[o].astype(np.float64)
    yt, yc = np.cumsum(ys * ts), np.cumsum(ys * (1 - ts))
    nt, nc = np.cumsum(ts), np.cumsum(1 - ts)
    ratio = np.divide(nt, nc, out=np.zeros_like(nt), where=nc > 0)
    q = yt - yc * ratio
    return np.concatenate([[0.0], np.arange(1, len(o) + 1, dtype=np.float64)]), np.concatenate([[0.0], q])


def _area(x: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum((x[1:] - x[:-1]) * (q[1:] + q[:-1]) / 2.0))


def qini(score: np.ndarray, y: np.ndarray, t: np.ndarray, seed: int = 0) -> dict:
    x, q = qini_curve(score, y, t, seed)
    n, total = x[-1], q[-1]
    a_model, a_random = _area(x, q), n * total / 2.0
    perfect = y * t - y * (1 - t)
    xp, qp = qini_curve(perfect, y, t, seed)
    a_perfect = _area(xp, qp)
    coef = (a_model - a_random) / (a_perfect - a_random) if a_perfect != a_random else 0.0
    return {"coefficient": float(coef), "area_model": a_model, "area_random": a_random,
            "area_perfect": a_perfect, "incremental_total": float(total)}


def qini_points(score, y, t, points: int = 201, seed: int = 0) -> dict:
    """Down-sampled curve for plotting: fraction targeted vs share of total incremental conversions."""
    x, q = qini_curve(score, y, t, seed)
    idx = np.linspace(0, len(x) - 1, points).round().astype(int)
    return {"frac": (x[idx] / x[-1]).tolist(), "incremental": q[idx].tolist()}


def smd(X: np.ndarray, t: np.ndarray, names: list[str]) -> pd.DataFrame:
    tb = t.astype(bool)
    rows = []
    for j, name in enumerate(names):
        a, b = X[tb, j].astype(np.float64), X[~tb, j].astype(np.float64)
        pooled = np.sqrt((a.var() + b.var()) / 2.0)
        s = (a.mean() - b.mean()) / pooled if pooled > 0 else 0.0
        rows.append({"feature": name, "mean_treated": float(a.mean()), "mean_control": float(b.mean()),
                     "smd": float(s), "balanced": bool(abs(s) < 0.1)})
    return pd.DataFrame(rows)


def propensity_summary(g: np.ndarray, t: np.ndarray) -> dict:
    tb = t.astype(bool)
    q = [0.0, 0.01, 0.5, 0.99, 1.0]
    return {"treated_quantiles": np.quantile(g[tb], q).round(4).tolist(),
            "control_quantiles": np.quantile(g[~tb], q).round(4).tolist(),
            "quantile_levels": q,
            "share_outside_0.05_0.95": float(np.mean((g < 0.05) | (g > 0.95)))}
