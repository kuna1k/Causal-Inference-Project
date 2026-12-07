"""S-, T- and X-learners for the conditional average treatment effect (CATE), XGBoost base models.

    S: one model on (x, t); tau(x) = mu(x, 1) - mu(x, 0). Regularization can ignore t and shrink tau to 0.
    T: one model per arm; tau(x) = mu1(x) - mu0(x). Noisy when one arm is small (here control is 15%).
    X (Kunzel et al. 2019): impute each unit's effect with the other arm's model
         D1 = y - mu0(x) on treated, D0 = mu1(x) - y on control,
       fit tau1 on (x, D1) and tau0 on (x, D0), then blend
         tau(x) = g(x) tau0(x) + (1 - g(x)) tau1(x),  g = P(T=1 | x).
       With g ~ 0.85 most weight goes to tau0, learned on control units through the well-estimated
       treated-arm model: built for unbalanced arms.
"""
from __future__ import annotations

import numpy as np
from xgboost import XGBClassifier, XGBRegressor

from adlift.config import XGB_PARAMS


def _clf(params: dict | None) -> XGBClassifier:
    return XGBClassifier(**(params or XGB_PARAMS), eval_metric="logloss")


def _reg(params: dict | None) -> XGBRegressor:
    return XGBRegressor(**(params or XGB_PARAMS))


class SLearner:
    name = "S-Learner"

    def __init__(self, params: dict | None = None):
        self.model = _clf(params)

    def fit(self, X, t, y, g=None):
        self.model.fit(np.column_stack([X, t]).astype(np.float32), y)
        return self

    def predict(self, X, g=None) -> np.ndarray:
        n = len(X)
        p1 = self.model.predict_proba(np.column_stack([X, np.ones(n)]).astype(np.float32))[:, 1]
        p0 = self.model.predict_proba(np.column_stack([X, np.zeros(n)]).astype(np.float32))[:, 1]
        return (p1 - p0).astype(np.float32)


class TLearner:
    name = "T-Learner"

    def __init__(self, params: dict | None = None):
        self.m1, self.m0 = _clf(params), _clf(params)

    def fit(self, X, t, y, g=None):
        t = t.astype(bool)
        self.m1.fit(X[t], y[t])
        self.m0.fit(X[~t], y[~t])
        return self

    def mu1(self, X):
        return self.m1.predict_proba(X)[:, 1]

    def mu0(self, X):
        return self.m0.predict_proba(X)[:, 1]

    def predict(self, X, g=None) -> np.ndarray:
        return (self.mu1(X) - self.mu0(X)).astype(np.float32)


class XLearner:
    name = "X-Learner"

    def __init__(self, params: dict | None = None, t_learner: TLearner | None = None):
        self.params = params
        self.t = t_learner                     # reuse a fitted T-learner's stage-1 models if given
        self.tau1, self.tau0 = _reg(params), _reg(params)

    def fit(self, X, t, y, g=None):
        if self.t is None:
            self.t = TLearner(self.params).fit(X, t, y)
        tb = t.astype(bool)
        yf = y.astype(np.float32)
        d1 = yf[tb] - self.t.mu0(X[tb])        # treated: observed - predicted control outcome
        d0 = self.t.mu1(X[~tb]) - yf[~tb]      # control: predicted treated outcome - observed
        self.tau1.fit(X[tb], d1)
        self.tau0.fit(X[~tb], d0)
        self.g_mean = float(np.mean(g)) if g is not None else float(tb.mean())
        return self

    def predict(self, X, g=None) -> np.ndarray:
        g = np.full(len(X), self.g_mean) if g is None else np.clip(g, 0.01, 0.99)
        return (g * self.tau0.predict(X) + (1 - g) * self.tau1.predict(X)).astype(np.float32)
