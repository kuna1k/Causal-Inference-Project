# Ad Lift: who does the ad actually work for?

Uplift modeling on the **Criteo Uplift v2.1** randomized ad experiment: **13,979,592 users**, 85% shown the ad
and 15% held out at random. Instead of asking "does the ad work on average?", the S-, T- and X-learners estimate
each user's treatment effect (the conditional average treatment effect, CATE) so that ad spend can go to the users
whose conversion the ad actually changes.

Everything below is measured on **2,795,572 held-out users** from observed outcomes, never from a model's own
predictions.

## Results

**The ad works on average.** Conversion is 0.307% when shown vs. 0.206% when held out: **+0.102 percentage points**
(95% CI 0.086 to 0.117, z = 12.9; bootstrap with 10,000 resamples: 0.086 to 0.117). That is a 49% relative lift.

**The effect is concentrated.** Rank users by predicted effect and split them into ten equal groups:

| Ranking | Qini coefficient | Top 10%: observed uplift (95% CI) | vs. average | Share of incremental conversions in top 10% | Calibration across deciles (Spearman) |
|---|---|---|---|---|---|
| S-learner | 0.151 | +0.638 pp (0.483 to 0.792) | 6.3× | 63% | 0.47 |
| T-learner | 0.111 | +0.604 pp (0.463 to 0.745) | 6.0× | 60% | 0.41 |
| **X-learner** | 0.147 | **+0.649 pp (0.501 to 0.796), z = 8.6** | **6.4×** | **64%** | **0.73** |
| Response model (ignores treatment) | 0.155 | +0.682 pp (0.526 to 0.837) | 6.7× | 67% | 0.82 |

- **X-learner** is the best-calibrated learner: its predicted effects line up with the observed ones across deciles
  (Spearman 0.73). The T-learner is the worst: it predicts a −0.13 pp effect for its bottom decile, which actually
  shows +0.13 pp. Its control model is trained on only the 15% control arm.
- **The honest finding: uplift modeling does not beat the simple baseline on this outcome.** A plain response model that
  ranks users by their chance of converting, and ignores the treatment completely, does as well (Qini 0.155 vs. 0.147).
  The ad raises conversion by about the same *relative* amount everywhere (+34% in the X-learner's top decile, +49% overall).
  So the *absolute* gain lands where people convert at all, and "who is likely to convert" already finds it. The
  placebo agrees: with treatment labels shuffled, the X-learner still puts about +0.4 pp in its top decile, because
  it still sorts users by their chance to convert.
- **No "sleeping dogs":** no decile shows a reliably negative effect (X-learner bottom decile +0.018 pp, CI −0.028 to 0.064).
- **What a targeted impression is worth.** Value per impression = observed uplift × average order value. The dataset has no
  revenue column, so the order value is an **assumed $20**: **$0.130 per impression** for the top decile vs.
  **$0.020** untargeted. Show the ad only where it costs less than that.

![Qini curves](results/figures/qini_curves.png)
![Uplift by decile](results/figures/uplift_by_decile.png)

## Checks

| Check | Result |
|---|---|
| Ingest reconciliation | 13,979,592 rows read = 13,979,592 written + 0 rejected (expected count enforced) |
| Covariate balance | max \|standardized mean difference\| = 0.049 across 12 features (balanced < 0.1) |
| Overlap | propensity of treatment 0.82 to 0.92 in both arms; no user outside [0.05, 0.95] |
| Placebo (treatment shuffled before training, X-learner, 3 runs) | Qini 0.042, −0.005, 0.009 vs. 0.147 with the real labels |
| ATE uncertainty | analytic (Welch) and bootstrap CIs agree to 0.002 pp |

![Placebo](results/figures/placebo.png) ![Covariate balance](results/figures/covariate_balance.png)

## Pipeline

```
data/criteo-research-uplift-v2.1.csv  (3.1 GB, 13,979,592 rows)
  └─ adlift.ingest    stream in 100K-row chunks → validate → float32 / int8 → one zstd Parquet (175 MB, ~15 s)
                      stable row_id per CSV row; deterministic 80/20 split from a hash of row_id
                      rows read = written + rejected, by reason; expected row count enforced; atomic write
  └─ adlift.pipeline  read only the needed columns → propensity (logistic) → S / T / X learners (XGBoost,
                      11.2M training rows) + response baseline + 3 placebo refits → metrics → results/ (~5 min)
  └─ app.py           Streamlit dashboard over results/metrics.json (read-only, nothing retrained)
```

Design choices:

- **Parquet, not CSV.** Typed columns (float32 features, int8 flags) and zstd compression make the file 17.7× smaller.
  Every later step reads only the columns it needs.
- **Split by a hash of row_id, not a random shuffle.** The same user is in the same split regardless of chunk size, row
  order or sampling, and a test proves it.
- **Observed outcomes for every reported number.** The CI is a bootstrap of the *observed* treated-minus-control
  difference. Resampling a binary arm is exactly Binomial(n, p̂), so 10,000 resamples of 2.8M users take milliseconds.
- **Qini normalized as in scikit-uplift**: (model − random) / (perfect − random), where 0 = random and 1 = perfect. Conversions are rare
  and noisy, so even the true effect scores far below 1: on the synthetic test data the oracle gets ≈ 0.11.
- **Standardized mean differences, not t-tests, for balance.** At millions of rows a t-test flags differences far too
  small to matter.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# download criteo-research-uplift-v2.1.csv(.gz) from https://ailab.criteo.com/criteo-uplift-prediction-dataset/ into data/
.venv/bin/python -m adlift.ingest          # CSV -> data/criteo_uplift.parquet + results/ingest_report.json
.venv/bin/python -m adlift.pipeline        # full run; --sample 5 for a quick 5% run
.venv/bin/streamlit run app.py
.venv/bin/python -m pytest -q              # offline tests on synthetic data with a known effect (CI runs them)
```

## Layout

```
adlift/config.py     paths, schema, tunables (ADLIFT_DATA env var overrides the data folder)
adlift/ingest.py     chunked CSV -> validated Parquet, hash split, reconciliation report
adlift/learners.py   S-, T-, X-learners (XGBoost base models)
adlift/metrics.py    ATE + CIs, deciles with CIs, Qini curve and coefficient, SMD, overlap
adlift/pipeline.py   end-to-end run -> results/metrics.json, results/deciles.csv, figures
adlift/figures.py    static figures
app.py               Streamlit dashboard
tests/               13 tests: learners recover a planted effect, metric properties, ingest reconciliation,
                     split stability, atomic failure on a truncated file
```

## History

The first version (first commit) trained on a 500K-row random sample, and computed its confidence interval and Qini
differently: it bootstrapped the model's own predictions, and used a custom Qini ratio. This version uses all
13,979,592 rows and the definitions above, and supersedes those numbers.

Data: Diemert et al., *A Large Scale Benchmark for Uplift Modeling* (Criteo AI Lab, 2018), CC BY-NC-SA 4.0.

## Tools

Built with [Claude Code](https://claude.com/claude-code) as an AI pair programmer. It helped audit the first
sandbox version's metrics, rebuild the pipeline to run on the full dataset, and extract the analytics reported
above. Every number in this README can be reproduced with `python -m adlift.ingest && python -m adlift.pipeline`.
