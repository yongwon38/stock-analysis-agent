"""ARIMAX, VAR and GARCH-t baselines (SPEC-§8.2-01 "ARIMAX/VAR, GARCH-t").

# REQ: SPEC-§8.2-01, PAPER-§7.1-08, SPEC-§1.2-02
All three read the same ``prepare_X`` matrix as every other baseline, as one contiguous calendar block.
The Samsung return feature there is standardized with training stats; VAR and GARCH-t forecast in those
units and map back to log returns with ``r = mean + std * z`` (``ret_affine``).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from arch.utility.exceptions import ConvergenceWarning as ArchConvergenceWarning
from arch.utility.exceptions import StartingValueWarning
from statsmodels.tools.sm_exceptions import ConvergenceWarning as SMConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.tchin.evaluation.calibration import Dist
from src.tchin.models.baselines.base import (
    AGE_SUFFIX,
    MASK_SUFFIX,
    TARGET_RET,
    check_contiguous,
    resolve_horizon,
    ret_affine,
)

# statsmodels emits these as plain UserWarning when its default starting values fall outside the region;
# the optimizer then starts from a feasible point. Only these exact messages are silenced.
_SARIMAX_START_MESSAGES = (
    r"Non-stationary starting autoregressive parameters",
    r"Non-invertible starting MA parameters",
)


class ARIMAX:
    """Direct regression of y_h(t) on the row-t prepared features with ARMA(p, q) errors (SARIMAX, trend 'c').

    Native Gaussian predictive distribution (``dist_source="native"``). Fit by L-BFGS (``maxiter``); the
    optimizer's convergence flag and iteration count are exposed as ``converged_`` / ``n_iter_`` (no raise).

    No-future rule: labels y_h(s) are realized only at s + h, so one-step filtering on recent labels would
    leak. The ARMA error part is therefore forecast only from the last training label (position T): row
    t > T gets the (t - T)-step-ahead error forecast plus exog(t)·β, with the matching forecast variance.
    Rows t <= T get NaN (no out-of-sample prediction exists for them).
    """

    name = "arimax"
    dist_source = "native"

    def __init__(self, p: int, q: int, maxiter: int = 1000):
        self.p, self.q, self.maxiter = int(p), int(q), int(maxiter)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        pos = check_contiguous(X)
        self.input_columns_ = list(X.columns)
        yv = y.reindex(X.index).to_numpy(dtype=float)
        valid = np.flatnonzero(np.isfinite(yv))
        if valid.size == 0:
            raise ValueError("no training labels")
        lo, hi = valid[0], valid[-1] + 1
        endog = yv[lo:hi]  # NaN labels inside the span are missing observations
        exog = X.to_numpy(dtype=float)[lo:hi]
        model = SARIMAX(endog, exog=exog, order=(self.p, 0, self.q), trend="c")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", SMConvergenceWarning)
            for msg in _SARIMAX_START_MESSAGES:
                warnings.filterwarnings("ignore", message=msg, category=UserWarning)
            # scipy's default function-evaluation cap (15000) binds first with ~225 parameters and numerical
            # gradients (~k + 1 evaluations each); scale it so that maxiter is the binding limit.
            maxfun = self.maxiter * (len(model.param_names) + 1)
            self.res_ = model.fit(disp=False, cov_type="none", method="lbfgs", maxiter=self.maxiter,
                                  maxfun=maxfun)
        for w in caught:
            if not issubclass(w.category, SMConvergenceWarning):
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        retvals = self.res_.mle_retvals or {}
        self.converged_ = bool(retvals.get("converged", False))
        self.n_iter_ = int(retvals.get("iterations", -1))
        k_trend, k_exog = model.k_trend, model.k_exog
        self.beta_ = np.asarray(self.res_.params[k_trend:k_trend + k_exog], dtype=float)
        self.last_pos_ = int(pos[hi - 1])

    def predict(self, X: pd.DataFrame) -> Dist:
        X = X[self.input_columns_]
        steps = check_contiguous(X) - self.last_pos_
        ok = steps >= 1
        loc = np.full(len(X), np.nan)
        scale = np.full(len(X), np.nan)
        if ok.any():
            K = int(steps[ok].max())
            fc = self.res_.get_forecast(steps=K, exog=np.zeros((K, self.beta_.size)))
            mean0 = np.asarray(fc.predicted_mean, dtype=float)  # error forecast (+ trend) with exog = 0
            var = np.asarray(fc.var_pred_mean, dtype=float)
            k = steps[ok] - 1
            loc[ok] = mean0[k] + X.to_numpy(dtype=float)[ok] @ self.beta_
            scale[ok] = np.sqrt(var[k])
        return Dist("normal", loc=loc, scale=scale)


class VARModel:
    """VAR(p) by equation-wise OLS; h-day forecast = sum of the iterated Samsung-return path.

    Endogenous series: the Samsung daily log-return feature plus every prepared column that is neither
    ``__mask`` nor ``__age``. Masks and ages are availability indicators, not dynamic variables, so they are
    not modelled as VAR equations. OLS uses ``numpy.linalg.lstsq`` (minimum-norm solution when the regressor
    matrix is singular); no ridge penalty, so the model stays a VAR. Point model: wrapped by ResidualT.
    Rows whose p-row state is not inside the X block (the first p - 1 rows) get NaN. Closed form:
    ``converged_`` is True.
    """

    name = "var"

    def __init__(self, p: int, horizon: int | None = None):
        self.p = int(p)
        self.horizon = horizon

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        check_contiguous(X)
        self.input_columns_ = list(X.columns)
        self.h_ = resolve_horizon(self.horizon, y)
        rest = [c for c in X.columns
                if c != TARGET_RET and not c.endswith(MASK_SUFFIX) and not c.endswith(AGE_SUFFIX)]
        self.endog_columns_ = [TARGET_RET] + rest
        self.mu_, self.sd_ = ret_affine(X)
        E = X[self.endog_columns_].to_numpy(dtype=float)
        n, k = E.shape
        if n <= self.p:
            raise ValueError("not enough rows for VAR(p)")
        Z = np.hstack([np.ones((n - self.p, 1))] + [E[self.p - j:n - j] for j in range(1, self.p + 1)])
        self.B_, *_ = np.linalg.lstsq(Z, E[self.p:], rcond=None)  # (1 + k p, k)
        self.converged_, self.n_iter_ = True, 0

    def predict_point(self, X: pd.DataFrame) -> np.ndarray:
        check_contiguous(X)
        E = X[self.endog_columns_].to_numpy(dtype=float)
        n, k = E.shape
        out = np.full(n, np.nan)
        rows = np.arange(self.p - 1, n)  # rows with a full state inside the block
        if rows.size == 0:
            return out
        # state at row t: [E_t, E_{t-1}, ..., E_{t-p+1}]
        S = np.hstack([E[rows - j] for j in range(self.p)])
        c, A = self.B_[0], self.B_[1:]
        cum = np.zeros(S.shape[0])
        for _ in range(self.h_):
            nxt = c + S @ A
            cum += nxt[:, 0]
            S = np.hstack([nxt, S[:, : k * (self.p - 1)]]) if self.p > 1 else nxt
        out[rows] = self.h_ * self.mu_ + self.sd_ * cum
        return out


class GARCHT:
    """Constant mean + GARCH(p, q) with Student-t innovations on the Samsung daily log return (arch package).

    arch convention: ``p`` is the ARCH order, ``q`` the GARCH order. Forecast at row t (information through t):
    loc = h × daily mean; variance = sum of the 1..h-step-ahead variance forecasts; df = fitted ν.
    Approximation (named): the h-day sum of t-innovations is not exactly Student-t; it is approximated as a
    Student-t with the same ν and matched variance, scale = sqrt(var (ν - 2) / ν). ``dist_source="native"``.
    """

    name = "garch_t"
    dist_source = "native"

    def __init__(self, p: int, q: int, horizon: int | None = None):
        self.p, self.q = int(p), int(q)
        self.horizon = horizon

    def _model(self, z: np.ndarray):
        return arch_model(z, mean="Constant", vol="GARCH", p=self.p, q=self.q, dist="t", rescale=False)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        check_contiguous(X)
        self.input_columns_ = list(X.columns)
        self.h_ = resolve_horizon(self.horizon, y)
        self.mu_, self.sd_ = ret_affine(X)
        z = X[TARGET_RET].to_numpy(dtype=float)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ArchConvergenceWarning)
            warnings.simplefilter("ignore", StartingValueWarning)
            res = self._model(z).fit(disp="off")
        for w in caught:
            if not issubclass(w.category, ArchConvergenceWarning):
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        self.params_ = res.params
        self.converged_ = int(res.convergence_flag) == 0
        self.n_iter_ = int(getattr(res.optimization_result, "nit", -1))

    def step_variances(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(daily mean, (n, h) step variances) in standardized units for each row of the contiguous block X.

        The variance recursion is filtered from the block's first row (arch backcast), so pass blocks that
        start at the fold's training start to match the fit.
        """
        check_contiguous(X)
        z = X[TARGET_RET].to_numpy(dtype=float)
        fc = self._model(z).fix(self.params_).forecast(horizon=self.h_, start=0, reindex=False)
        return fc.mean.to_numpy()[:, 0], fc.variance.to_numpy()

    def predict(self, X: pd.DataFrame) -> Dist:
        mean_z, var_z = self.step_variances(X)
        nu = float(self.params_["nu"])
        loc = self.h_ * (self.mu_ + self.sd_ * mean_z)
        var = self.sd_**2 * var_z.sum(axis=1)
        scale = np.sqrt(var * (nu - 2.0) / nu)
        return Dist("t", loc=loc, scale=scale, df=np.full(len(X), nu))
