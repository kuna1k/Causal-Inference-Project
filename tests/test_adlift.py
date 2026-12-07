"""Offline tests on small synthetic data with a known treatment effect (no Criteo download needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from adlift import metrics as M
from adlift.config import FEATURES, FLAGS
from adlift.ingest import ingest, is_test
from adlift.learners import SLearner, TLearner, XLearner

FAST = dict(n_estimators=60, max_depth=3, learning_rate=0.1, tree_method="hist", random_state=0, n_jobs=2)


def synthetic(n=80_000, seed=0):
    """85/15 RCT; the ad adds 6 pp conversion only for users with x1 > 0, nothing otherwise."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)).astype(np.float32)
    t = (rng.random(n) < 0.85).astype(np.int8)
    tau = np.where(X[:, 1] > 0, 0.06, 0.0)
    p = 1 / (1 + np.exp(-(-3 + 0.5 * X[:, 0]))) + t * tau
    y = (rng.random(n) < p).astype(np.int8)
    return X, t, y, tau


# --------------------------------------------------------------------------------------------- learners
@pytest.mark.parametrize("cls", [TLearner, XLearner])
def test_learners_recover_who_responds(cls):
    X, t, y, tau = synthetic()
    Xte, tte, yte, tau_te = synthetic(seed=1)
    cate = cls(FAST).fit(X, t, y).predict(Xte)
    assert np.corrcoef(cate, tau_te)[0, 1] > 0.5
    # the normalized Qini is capped by outcome noise: even the true effect scores ~0.11 here, so compare to it
    oracle = M.qini(tau_te + np.random.default_rng(0).normal(0, 1e-6, len(tau_te)), yte, tte)["coefficient"]
    assert M.qini(cate, yte, tte)["coefficient"] > 0.7 * oracle > 0.05


def test_s_learner_runs_and_ranks_positively():
    X, t, y, _ = synthetic()
    Xte, tte, yte, _ = synthetic(seed=1)
    cate = SLearner(FAST).fit(X, t, y).predict(Xte)
    assert cate.shape == (len(Xte),)
    assert M.qini(cate, yte, tte)["coefficient"] > 0


def test_x_learner_reuses_a_fitted_t_learner():
    X, t, y, _ = synthetic(20_000)
    tl = TLearner(FAST).fit(X, t, y)
    xl = XLearner(FAST, t_learner=tl).fit(X, t, y)
    assert xl.t is tl


# ---------------------------------------------------------------------------------------------- metrics
def test_ate_ci_covers_the_true_effect_and_bootstrap_agrees():
    X, t, y, tau = synthetic(200_000)
    a, b = M.ate(y, t), M.bootstrap_ate(y, t, B=4000)
    assert a["ci_low"] < tau.mean() < a["ci_high"]
    assert abs(b["ci_low"] - a["ci_low"]) < 0.002 and abs(b["ci_high"] - a["ci_high"]) < 0.002


def test_qini_is_one_for_perfect_ranking_and_near_zero_for_random():
    _, t, y, _ = synthetic(100_000)
    perfect = y * t - y * (1 - t)
    assert M.qini(perfect, y, t)["coefficient"] == pytest.approx(1.0)
    rnd = np.random.default_rng(3).random(len(y))
    assert abs(M.qini(rnd, y, t)["coefficient"]) < 0.1
    assert M.qini(-perfect, y, t)["coefficient"] < 0


def test_deciles_are_equal_sized_and_ordered_even_with_ties():
    _, t, y, _ = synthetic(10_003)
    score = np.repeat([0.0, 1.0], [8000, 2003])          # heavy ties, like near-zero predicted effects
    d = M.deciles(score, y, t)
    assert d["n"].max() - d["n"].min() <= 1
    assert d["n"].sum() == 10_003
    assert d["predicted_cate"].is_monotonic_decreasing


def test_top_share_sums_to_one_over_all_deciles():
    X, t, y, tau = synthetic(50_000)
    d = M.deciles(tau + np.random.default_rng(0).normal(0, 1e-3, len(tau)), y, t)
    assert M.top_share(d, M.ate(y, t)["ate"], 10) == pytest.approx(
        (d["n"] * d["uplift"]).sum() / (d["n"].sum() * M.ate(y, t)["ate"]))


def test_smd_zero_for_identical_arms():
    X = np.tile(np.arange(10, dtype=np.float32).reshape(-1, 1), (2, 1))
    t = np.repeat([1, 0], 10)
    assert M.smd(X, t, ["a"]).loc[0, "smd"] == 0


# ----------------------------------------------------------------------------------------------- ingest
def _csv(path, n=2_500, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 12)), columns=FEATURES)
    for c in FLAGS:
        df[c] = (rng.random(n) < 0.3).astype(int)
    df.loc[5, "f3"] = np.nan          # missing feature
    df.loc[9, "visit"] = 2            # invalid flag
    df.to_csv(path, index=False)
    return df


def test_ingest_reconciles_and_rejects_with_reasons(tmp_path):
    _csv(tmp_path / "raw.csv")
    rep = ingest(tmp_path / "raw.csv", tmp_path / "out.parquet", chunk_rows=700, expected_rows=None, quiet=True)
    assert rep["rows_read"] == 2_500
    assert rep["rows_read"] == rep["rows_written"] + rep["rows_rejected"]
    assert rep["reject_reasons"] == {"missing_feature": 1, "bad_flag": 1}
    tbl = pq.read_table(tmp_path / "out.parquet")
    assert tbl.num_rows == 2_498 and 5 not in set(tbl["row_id"].to_pylist())
    assert tbl.schema.field("f0").type == "float" and tbl.schema.field("treatment").type == "int8"


def test_split_does_not_depend_on_chunk_size(tmp_path):
    _csv(tmp_path / "raw.csv")
    a = ingest(tmp_path / "raw.csv", tmp_path / "a.parquet", chunk_rows=300, expected_rows=None, quiet=True)
    b = ingest(tmp_path / "raw.csv", tmp_path / "b.parquet", chunk_rows=1_000, expected_rows=None, quiet=True)
    ta = pq.read_table(tmp_path / "a.parquet").to_pandas()
    tb = pq.read_table(tmp_path / "b.parquet").to_pandas()
    pd.testing.assert_frame_equal(ta, tb)
    assert a["test_share"] == b["test_share"]


def test_row_count_check_fails_on_truncated_file(tmp_path):
    _csv(tmp_path / "raw.csv", n=100)
    with pytest.raises(ValueError, match="expected"):
        ingest(tmp_path / "raw.csv", tmp_path / "out.parquet", expected_rows=101, quiet=True)
    assert not (tmp_path / "out.parquet").exists()            # nothing half-written left behind


def test_hash_split_is_about_twenty_percent_and_stable():
    ids = np.arange(1_000_000)
    s = is_test(ids)
    assert 0.198 < s.mean() < 0.202
    assert np.array_equal(s, is_test(ids))
