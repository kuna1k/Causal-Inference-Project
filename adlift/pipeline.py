"""End to end on the full dataset: Parquet -> propensity -> S/T/X learners -> evaluation -> results/.

    python -m adlift.ingest                 # once: 3.1 GB CSV -> 175 MB Parquet (~15 s)
    python -m adlift.pipeline               # train on all 11.2M train rows, evaluate on 2.8M held-out users
    python -m adlift.pipeline --sample 5    # quick run on a 5% hash sample of both splits

Everything reported is computed on the held-out test split from observed outcomes. The policy numbers use
an ASSUMED $20 average order value, because the dataset has no revenue column.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from adlift import metrics as M
from adlift.config import (AOV, FEATURES, FIGURES, OUTCOME, PARQUET, PROPENSITY_CLIP, PROPENSITY_FIT_ROWS,
                           RESULTS, SEED, TREATMENT)
from adlift.ingest import _splitmix64
from adlift.learners import SLearner, TLearner, XLearner


def load(test: bool, sample_pct: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tbl = pq.read_table(PARQUET, columns=["row_id"] + FEATURES + [TREATMENT, OUTCOME],
                        filters=[("is_test", "=", test)])
    if sample_pct < 100:
        with np.errstate(over="ignore"):
            h = _splitmix64(tbl["row_id"].to_numpy().astype(np.uint64) ^ np.uint64(SEED + 1)) % np.uint64(100)
        tbl = tbl.filter(h < np.uint64(sample_pct))
    X = np.column_stack([tbl[f].to_numpy() for f in FEATURES]).astype(np.float32)
    return X, tbl[TREATMENT].to_numpy().astype(np.int8), tbl[OUTCOME].to_numpy().astype(np.int8)


def fit_propensity(X: np.ndarray, t: np.ndarray):
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), size=min(PROPENSITY_FIT_ROWS, len(X)), replace=False)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X[idx], t[idx])
    return model


def propensity(model, X: np.ndarray) -> np.ndarray:
    return np.clip(model.predict_proba(X)[:, 1], *PROPENSITY_CLIP).astype(np.float32)


def evaluate(name: str, cate: np.ndarray, y: np.ndarray, t: np.ndarray, overall: dict) -> dict:
    dec = M.deciles(cate, y, t, seed=SEED)
    q = M.qini(cate, y, t, seed=SEED)
    top = dec.iloc[0]
    return {
        "predicted_ate": float(cate.mean()),
        "cate_std": float(cate.std()),
        "qini": q,
        "qini_curve": M.qini_points(cate, y, t, seed=SEED),
        "deciles": dec.to_dict(orient="records"),
        "top_decile_uplift": float(top["uplift"]),
        "top_decile_ci": [float(top["ci_low"]), float(top["ci_high"])],
        "top_decile_z": float(top["z"]),
        "bottom_decile_uplift": float(dec.iloc[-1]["uplift"]),
        "bottom_decile_ci": [float(dec.iloc[-1]["ci_low"]), float(dec.iloc[-1]["ci_high"])],
        "lift_ratio_top_decile": float(top["uplift"] / overall["ate"]),
        "share_incremental_top10": M.top_share(dec, overall["ate"], 1),
        "share_incremental_top20": M.top_share(dec, overall["ate"], 2),
        "share_incremental_top30": M.top_share(dec, overall["ate"], 3),
        "spearman_pred_vs_observed_deciles": float(pd.Series(dec["predicted_cate"]).corr(
            pd.Series(dec["uplift"]), method="spearman")),
    }


def run(sample_pct: int = 100, placebo_runs: int = 3) -> dict:
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)  # noqa: E731

    Xtr, ttr, ytr = load(False, sample_pct)
    Xte, tte, yte = load(True, sample_pct)
    log(f"train {len(Xtr):,} rows | test {len(Xte):,} rows")

    prop = fit_propensity(Xtr, ttr)
    gtr, gte = propensity(prop, Xtr), propensity(prop, Xte)
    log("propensity fitted")

    overall = M.ate(yte, tte)
    boot = M.bootstrap_ate(yte, tte, seed=SEED)
    out: dict = {
        "data": {"train_rows": len(Xtr), "test_rows": len(Xte), "sample_pct": sample_pct,
                 "train_treatment_share": float(ttr.mean()), "test_treatment_share": float(tte.mean()),
                 "test_conversion_rate": float(yte.mean())},
        "observed_ate_test": overall,
        "bootstrap_ate_test": boot,
        "balance_smd": M.smd(np.vstack([Xtr, Xte]), np.concatenate([ttr, tte]), FEATURES).to_dict(orient="records"),
        "propensity_test": M.propensity_summary(gte, tte),
        "learners": {},
    }

    s = SLearner().fit(Xtr, ttr, ytr)
    log("S-learner fitted")
    tl = TLearner().fit(Xtr, ttr, ytr)
    log("T-learner fitted")
    xl = XLearner(t_learner=tl).fit(Xtr, ttr, ytr, gtr)
    log("X-learner fitted")
    cates = {"S-Learner": s.predict(Xte), "T-Learner": tl.predict(Xte), "X-Learner": xl.predict(Xte, gte)}
    for name, cate in cates.items():
        out["learners"][name] = evaluate(name, cate, yte, tte, overall)
        log(f"{name}: qini {out['learners'][name]['qini']['coefficient']:.4f}")

    # baseline: a response model ranks by P(convert), ignoring treatment. Uplift modeling must beat it to matter
    from xgboost import XGBClassifier
    from adlift.config import XGB_PARAMS
    resp = XGBClassifier(**XGB_PARAMS, eval_metric="logloss").fit(Xtr, ytr)
    out["baselines"] = {"Response model": evaluate("Response model", resp.predict_proba(Xte)[:, 1].astype(np.float32),
                                                   yte, tte, overall)}
    log(f"Response model: qini {out['baselines']['Response model']['qini']['coefficient']:.4f}")

    # placebo: scramble treatment in train, refit X; the ranking skill on real test labels should vanish
    rng = np.random.default_rng(SEED)
    plac = []
    for i in range(placebo_runs):
        ts = rng.permutation(ttr)
        c = XLearner().fit(Xtr, ts, ytr, gtr).predict(Xte, gte)
        plac.append({"predicted_ate": float(c.mean()), "qini": M.qini(c, yte, tte, seed=SEED)["coefficient"],
                     "top_decile_uplift": float(M.deciles(c, yte, tte, seed=SEED).iloc[0]["uplift"])})
        log(f"placebo {i + 1}: qini {plac[-1]['qini']:.4f}")
    out["placebo_x_learner"] = plac

    x = out["learners"]["X-Learner"]
    out["policy"] = {
        "aov_assumed": AOV,
        "breakeven_per_impression_top_decile": x["top_decile_uplift"] * AOV,
        "breakeven_per_impression_untargeted": overall["ate"] * AOV,
        "breakeven_per_impression_by_decile": [d["uplift"] * AOV for d in x["deciles"]],
        "note": "value of one impression = observed uplift x AOV; show the ad where the price is below it",
    }
    out["seconds"] = round(time.time() - t0, 1)
    return out


def save(out: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(out, indent=1))
    rows = []
    for name, r in out["learners"].items():
        for d in r["deciles"]:
            rows.append({"learner": name, **d})
    pd.DataFrame(rows).to_csv(RESULTS / "deciles.csv", index=False)
    from adlift.figures import make_all
    make_all(out, FIGURES)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train and evaluate S/T/X learners on the full dataset.")
    ap.add_argument("--sample", type=int, default=100, help="percent of rows to use (hash sample), default all")
    ap.add_argument("--placebo", type=int, default=3, help="placebo refits of the X-learner")
    a = ap.parse_args()
    out = run(a.sample, a.placebo)
    save(out)
    x, o = out["learners"]["X-Learner"], out["observed_ate_test"]
    print(json.dumps({"observed_ate": o["ate"], "ate_ci": [o["ci_low"], o["ci_high"]],
                      "x_qini": x["qini"]["coefficient"], "x_top_decile": x["top_decile_uplift"],
                      "x_top_z": x["top_decile_z"], "x_lift": x["lift_ratio_top_decile"],
                      "x_share_top10": x["share_incremental_top10"],
                      "response_qini": out["baselines"]["Response model"]["qini"]["coefficient"],
                      "seconds": out["seconds"]}, indent=1))


if __name__ == "__main__":
    main()
