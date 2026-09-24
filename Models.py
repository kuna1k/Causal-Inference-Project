"""
models.py — S-Learner, T-Learner, and X-Learner meta-learner implementations
for causal uplift (CATE) estimation using XGBoost as the base learner.

Each class exposes:
    fit(X_train, T_train, Y_train, propensity_train=None)
    predict_cate(X, propensity=None) -> np.ndarray

Usage:
    python src/models.py   (runs a quick smoke test)
"""

import logging
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)

# Shared XGBoost hyper-parameters

XGB_PARAMS = dict(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    eval_metric="logloss",
    use_label_encoder=False,
)


def _make_xgb() -> XGBClassifier:
    """Factory function that returns a fresh XGBClassifier with shared params."""
    return XGBClassifier(**XGB_PARAMS)


# S-Learner

class SLearner:
    """Single-model meta-learner.

    Appends the treatment indicator T as an additional binary feature and
    trains a single XGBClassifier on (X, T) → Y.

    CATE is estimated as:
        τ(x) = P(Y=1 | X=x, T=1) − P(Y=1 | X=x, T=0)

    The S-Learner is simple and handles interactions between T and X
    implicitly, but it can under-estimate treatment effects when the
    learner shrinks the treatment coefficient toward zero.

    Parameters
    ----------
    None — all hyper-parameters are fixed to the shared XGB_PARAMS dict.
    """

    def __init__(self) -> None:
        self.model: XGBClassifier = _make_xgb()
        self._fitted: bool = False

    def fit(
        self,
        X_train: np.ndarray,
        T_train: np.ndarray,
        Y_train: np.ndarray,
        propensity_train: Optional[np.ndarray] = None,
    ) -> "SLearner":
        """Fit the single XGBClassifier on (X, T) → Y.

        Parameters
        ----------
        X_train : np.ndarray, shape (n, p)
            Feature matrix.
        T_train : np.ndarray, shape (n,)
            Binary treatment indicator (0 or 1).
        Y_train : np.ndarray, shape (n,)
            Binary outcome.
        propensity_train : np.ndarray, optional
            Not used by S-Learner, accepted for API consistency.

        Returns
        -------
        self
        """
        T_col = T_train.reshape(-1, 1).astype(float)
        XT = np.hstack([X_train, T_col])
        logger.info("S-Learner: fitting on %d samples, %d features…", *XT.shape)
        self.model.fit(XT, Y_train.astype(int))
        self._fitted = True
        logger.info("S-Learner: training complete.")
        return self

    def predict_cate(
        self,
        X: np.ndarray,
        propensity: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict CATE as the difference in P(Y=1) under T=1 vs T=0.

        Parameters
        ----------
        X : np.ndarray, shape (n, p)
        propensity : np.ndarray, optional
            Not used by S-Learner.

        Returns
        -------
        np.ndarray, shape (n,)
            Estimated CATE for each sample.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before predict_cate().")

        n = X.shape[0]
        ones = np.ones((n, 1), dtype=float)
        zeros = np.zeros((n, 1), dtype=float)

        XT1 = np.hstack([X, ones])
        XT0 = np.hstack([X, zeros])

        mu1 = self.model.predict_proba(XT1)[:, 1]
        mu0 = self.model.predict_proba(XT0)[:, 1]
        return mu1 - mu0


# T-Learner

class TLearner:
    """Two-model meta-learner.

    Trains separate response surfaces on treated and control units:
        μ₁(x) = E[Y | X=x, T=1]   (trained on treated units)
        μ₀(x) = E[Y | X=x, T=0]   (trained on control units)

    CATE is estimated as:
        τ(x) = μ₁(x) − μ₀(x)

    The T-Learner avoids regularisation bias from pooling treatment and
    control, but can overfit when one group is small.

    Parameters
    ----------
    None — hyper-parameters taken from shared XGB_PARAMS.
    """

    def __init__(self) -> None:
        self.model_treated: XGBClassifier = _make_xgb()
        self.model_control: XGBClassifier = _make_xgb()
        self._fitted: bool = False

    def fit(
        self,
        X_train: np.ndarray,
        T_train: np.ndarray,
        Y_train: np.ndarray,
        propensity_train: Optional[np.ndarray] = None,
    ) -> "TLearner":
        """Fit one XGBClassifier on treated units and one on control units.

        Parameters
        ----------
        X_train : np.ndarray, shape (n, p)
        T_train : np.ndarray, shape (n,)
        Y_train : np.ndarray, shape (n,)
        propensity_train : np.ndarray, optional
            Not used by T-Learner.

        Returns
        -------
        self
        """
        mask_treated = T_train.astype(bool)
        mask_control = ~mask_treated

        X1, Y1 = X_train[mask_treated], Y_train[mask_treated]
        X0, Y0 = X_train[mask_control], Y_train[mask_control]

        logger.info("T-Learner: treated n=%d, control n=%d", len(X1), len(X0))
        logger.info("T-Learner: fitting treated model…")
        self.model_treated.fit(X1, Y1.astype(int))

        logger.info("T-Learner: fitting control model…")
        self.model_control.fit(X0, Y0.astype(int))

        self._fitted = True
        logger.info("T-Learner: training complete.")
        return self

    def _mu1(self, X: np.ndarray) -> np.ndarray:
        return self.model_treated.predict_proba(X)[:, 1]

    def _mu0(self, X: np.ndarray) -> np.ndarray:
        return self.model_control.predict_proba(X)[:, 1]

    def predict_cate(
        self,
        X: np.ndarray,
        propensity: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict CATE as μ₁(x) − μ₀(x).

        Parameters
        ----------
        X : np.ndarray, shape (n, p)
        propensity : np.ndarray, optional
            Not used by T-Learner.

        Returns
        -------
        np.ndarray, shape (n,)
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before predict_cate().")
        return self._mu1(X) - self._mu0(X)


# X-Learner


class XLearner:
    """Cross-fitting meta-learner (Künzel et al., 2019).

    The X-Learner is particularly well-suited to settings with unbalanced
    treatment/control group sizes (as in Criteo ≈ 85/15).

    **Stage 1** — Fit a T-Learner to get initial response surface estimates
    μ₁(x) and μ₀(x).

    **Stage 2** — Compute *imputed treatment effects* for each unit:
        D₁ᵢ = Yᵢ − μ₀(Xᵢ)   for treated units  (actual outcome minus
                                                   counterfactual control)
        D₀ᵢ = μ₁(Xᵢ) − Yᵢ   for control units  (predicted treated minus
                                                   actual outcome)

    Fit a CATE model on each group:
        τ₁(x) trained on (X₁, D₁)
        τ₀(x) trained on (X₀, D₀)

    **Final estimate** — Propensity-weighted combination:
        τ(x) = g(x) · τ₀(x) + (1 − g(x)) · τ₁(x)

    where g(x) = P(T=1|X=x) is the propensity score.

    Weighting by g(x) up-weights the control CATE model τ₀ when T=1 is
    rare, and vice versa — giving more weight to the better-estimated model.

    Parameters
    ----------
    None — hyper-parameters taken from shared XGB_PARAMS.
    """

    def __init__(self) -> None:
        # Stage 1: T-Learner response surfaces
        self.t_learner: TLearner = TLearner()

        # Stage 2: CATE models on imputed treatment effects
        from xgboost import XGBRegressor

        self.cate_model_treated: XGBRegressor = XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        )
        self.cate_model_control: XGBRegressor = XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        )
        self._fitted: bool = False

    def fit(
        self,
        X_train: np.ndarray,
        T_train: np.ndarray,
        Y_train: np.ndarray,
        propensity_train: Optional[np.ndarray] = None,
    ) -> "XLearner":
        """Fit the full X-Learner pipeline.

        Parameters
        ----------
        X_train : np.ndarray, shape (n, p)
            Feature matrix.
        T_train : np.ndarray, shape (n,)
            Binary treatment indicator.
        Y_train : np.ndarray, shape (n,)
            Binary outcome.
        propensity_train : np.ndarray, optional
            Pre-computed propensity scores P(T=1|X). If None, a uniform
            score of 0.5 is used — providing propensity scores is strongly
            recommended for correct weighting.

        Returns
        -------
        self
        """
        T = T_train.astype(bool)
        Y = Y_train.astype(float)

        mask_treated = T
        mask_control = ~T

        X1, Y1 = X_train[mask_treated], Y[mask_treated]
        X0, Y0 = X_train[mask_control], Y[mask_control]

        # Stage 1: fit T-Learner

        logger.info("X-Learner Stage 1: fitting T-Learner…")
        self.t_learner.fit(X_train, T_train, Y_train)

        mu0_on_treated = self.t_learner._mu0(X1)   # counterfactual for treated
        mu1_on_control = self.t_learner._mu1(X0)   # counterfactual for control

        # Stage 2: imputed treatment effects

        D1 = Y1 - mu0_on_treated   # treated: actual − predicted control
        D0 = mu1_on_control - Y0   # control: predicted treated − actual

        logger.info(
            "X-Learner Stage 2: D1 mean=%.4f std=%.4f | D0 mean=%.4f std=%.4f",
            D1.mean(), D1.std(), D0.mean(), D0.std(),
        )

        logger.info("X-Learner Stage 2: fitting CATE model on treated units (n=%d)…", len(X1))
        self.cate_model_treated.fit(X1, D1)

        logger.info("X-Learner Stage 2: fitting CATE model on control units (n=%d)…", len(X0))
        self.cate_model_control.fit(X0, D0)

        # Store propensity for use at predict time if not provided later
        if propensity_train is not None:
            self._propensity_mean = float(np.mean(propensity_train))
        else:
            self._propensity_mean = float(T_train.mean())

        self._fitted = True
        logger.info("X-Learner: training complete.")
        return self

    def predict_cate(
        self,
        X: np.ndarray,
        propensity: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict CATE using propensity-weighted combination of Stage 2 models.

        τ(x) = g(x) · τ₀(x) + (1 − g(x)) · τ₁(x)

        Parameters
        ----------
        X : np.ndarray, shape (n, p)
        propensity : np.ndarray, optional, shape (n,)
            P(T=1|X). Falls back to the training-set mean if not supplied.

        Returns
        -------
        np.ndarray, shape (n,)
            Estimated CATE for each sample.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before predict_cate().")

        tau1 = self.cate_model_treated.predict(X)   # τ₁(x): from treated units
        tau0 = self.cate_model_control.predict(X)   # τ₀(x): from control units

        if propensity is None:
            logger.warning(
                "No propensity scores provided at predict time; using training mean %.4f.",
                self._propensity_mean,
            )
            g = np.full(X.shape[0], self._propensity_mean)
        else:
            g = np.clip(propensity, 0.01, 0.99)

        # Propensity-weighted average
        # When P(T=1) is high (T is common) → weight τ₁ (from treated units) more
        # When P(T=1) is low  (T is rare)  → weight τ₀ (from control units) more
        tau = g * tau0 + (1.0 - g) * tau1
        return tau


# Model registry

MODEL_REGISTRY: dict[str, type] = {
    "S-Learner": SLearner,
    "T-Learner": TLearner,
    "X-Learner": XLearner,
}


def train_all_models(
    X_train: np.ndarray,
    T_train: np.ndarray,
    Y_train: np.ndarray,
    propensity_train: Optional[np.ndarray] = None,
) -> dict[str, object]:
    """Convenience function: fit all three meta-learners and return them.

    Parameters
    ----------
    X_train : np.ndarray
    T_train : np.ndarray
    Y_train : np.ndarray
    propensity_train : np.ndarray, optional

    Returns
    -------
    dict[str, object]
        Keys: 'S-Learner', 'T-Learner', 'X-Learner'
    """
    fitted_models = {}
    for name, cls in MODEL_REGISTRY.items():
        logger.info("=" * 60)
        logger.info("Training %s…", name)
        model = cls()
        model.fit(X_train, T_train, Y_train, propensity_train=propensity_train)
        fitted_models[name] = model
    return fitted_models


# CLI smoke test (Updated for user Desktop setup)

if __name__ == "__main__":
    import json

    logging.basicConfig(level=logging.INFO)

    # 1. Point exactly to where user Parquet files were saved
    HOME_DIR = Path.home()
    PROJECT_DIR = HOME_DIR / "Desktop" / "Causal Inference Project"
    DATA_DIR = PROJECT_DIR / "processed_data"
    RESULTS_DIR = PROJECT_DIR / "results"

    train_path = DATA_DIR / "train.parquet"
    test_path = DATA_DIR / "test.parquet"

    if not train_path.exists():
        logger.error(f"Could not find {train_path}. Did the preprocess script finish?")
        sys.exit(1)

    # 2. Hardcode the columns so we don't need to import from Preprocessing.py
    FEATURE_COLS = [f"f{i}" for i in range(12)]
    TREATMENT_COL = "treatment"

    logger.info("Loading processed data…")
    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    X_train = train_df[FEATURE_COLS].values
    T_train = train_df[TREATMENT_COL].values
    Y_train = train_df["conversion"].values
    prop_train = train_df["propensity"].values

    X_test = test_df[FEATURE_COLS].values
    T_test = test_df[TREATMENT_COL].values
    Y_test = test_df["conversion"].values
    prop_test = test_df["propensity"].values

    # Train all 3 Meta-Learners
    models = train_all_models(X_train, T_train, Y_train, prop_train)

    cate_results = {}
    for name, model in models.items():
        prop = prop_test if isinstance(model, XLearner) else None
        cate = model.predict_cate(X_test, propensity=prop)
        ate = float(cate.mean())
        cate_results[name] = {"ate": ate, "cate_std": float(cate.std())}
        logger.info("%s — ATE=%.5f, std=%.5f", name, ate, cate.std())

    # Save the results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(RESULTS_DIR / "cate_summary.json", "w") as f:
        json.dump(cate_results, f, indent=2)
    logger.info(f"Saved cate_summary.json to {RESULTS_DIR}")