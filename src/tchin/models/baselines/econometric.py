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
from scipy.linalg import solve_discrete_lyapunov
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


def _arma_ssm(ar, ma, sigma2):
    """Harvey state-space form of a zero-mean ARMA(p, q): (T, R, RQR', stationary P0)."""
    ar, ma = np.atleast_1d(np.asarray(ar, float)), np.atleast_1d(np.asarray(ma, float))
    m = max(ar.size, ma.size + 1, 1)
    T = np.zeros((m, m))
    T[: ar.size, 0] = ar
    T[np.arange(m - 1), np.arange(1, m)] = 1.0
    R = np.zeros(m)
    R[0] = 1.0
    R[1:ma.size + 1] = ma
    RQR = sigma2 * np.outer(R, R)
    P0 = solve_discrete_lyapunov(T, RQR)
    return T, RQR, P0


def arma_whiten(Y: np.ndarray, ar, ma, sigma2: float, return_state: bool = False):
    """Exact Kalman-filter whitening of each column of Y under a zero-mean stationary ARMA(p, q).

    Returns standardized innovations W (NaN on missing rows; a row is missing if any column is NaN) and the
    exact Gaussian log-likelihood per column. The filter is linear in the data and its gains do not depend
    on the data, so whitening [y, Z] column-wise gives the GLS transform of y and Z.
    With ``return_state`` also returns the one-step-ahead state mean (m, C) and covariance after the last row.
    """
    Y = np.asarray(Y, dtype=float)
    n, C = Y.shape
    T, RQR, P = _arma_ssm(ar, ma, sigma2)
    a = np.zeros((T.shape[0], C))
    W = np.full((n, C), np.nan)
    ll = np.zeros(C)
    missing = np.isnan(Y).any(axis=1)
    log2pi = np.log(2.0 * np.pi)
    for t in range(n):
        if missing[t]:
            a = T @ a
            P = T @ P @ T.T + RQR
            continue
        v = Y[t] - a[0]
        F = P[0, 0]
        W[t] = v / np.sqrt(F)
        ll -= 0.5 * (log2pi + np.log(F) + v * v / F)
        K = (T @ P[:, 0]) / F
        a = T @ a + np.outer(K, v)
        P = T @ P @ T.T - F * np.outer(K, K) + RQR
    if return_state:
        return W, ll, a, P
    return W, ll


class ARIMAX:
    """Direct regression of y_h(t) on [1, row-t prepared features] with ARMA(p, q) errors.

    Native Gaussian predictive distribution (``dist_source="native"``).

    Estimator (the source names the model, not the estimator): iterated feasible GLS.
    (a) β by OLS of y_h on [1, exog]; (b) ARMA(p, q) fit to the residuals by exact MLE (statsmodels SARIMAX,
    no exog, trend "n": only p + q + 1 parameters, the intercept lives in β); (c) y and [1, exog] whitened by
    the exact Kalman filter of that ARMA process and β re-estimated by OLS on the whitened data (GLS);
    (d) repeat (b)–(c) until the relative change of (β, ARMA params) < ``tol`` or ``max_outer`` iterations.
    Each step maximizes the exact likelihood in one block, so the log-likelihood never decreases.
    ``converged_`` = final inner ARMA MLE converged and outer loop converged; ``n_iter_`` = outer iterations.

    No-future rule: labels y_h(s) are realized only at s + h, so one-step filtering on recent labels would
    leak. The ARMA error part is therefore forecast only from the last training label (position T): row
    t > T gets x_t·β plus the (t - T)-step-ahead error forecast, with the ARMA forecast variance.
    Rows t <= T get NaN (no out-of-sample prediction exists for them).
    """

    name = "arimax"
    dist_source = "native"

    def __init__(self, p: int, q: int, maxiter: int = 1000, max_outer: int = 20, tol: float = 1e-6):
        self.p, self.q, self.maxiter = int(p), int(q), int(maxiter)
        self.max_outer, self.tol = int(max_outer), float(tol)

    def _split(self, params):
        return params[: self.p], params[self.p:self.p + self.q], float(params[-1])

    def _fit_arma(self, u: np.ndarray, start):
        model = SARIMAX(u, order=(self.p, 0, self.q), trend="n")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", SMConvergenceWarning)
            for msg in _SARIMAX_START_MESSAGES:
                warnings.filterwarnings("ignore", message=msg, category=UserWarning)
            res = model.fit(disp=False, cov_type="none", method="lbfgs", maxiter=self.maxiter,
                            start_params=start)
        for w in caught:
            if not issubclass(w.category, SMConvergenceWarning):
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        converged = bool((res.mle_retvals or {}).get("converged", False))
        return np.asarray(res.params, dtype=float), converged, float(res.llf)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        pos = check_contiguous(X)
        self.input_columns_ = list(X.columns)
        yv = y.reindex(X.index).to_numpy(dtype=float)
        valid = np.flatnonzero(np.isfinite(yv))
        if valid.size == 0:
            raise ValueError("no training labels")
        lo, hi = valid[0], valid[-1] + 1
        ys = yv[lo:hi]  # NaN labels inside the span are missing observations
        obs = np.isfinite(ys)
        Z = np.column_stack([np.ones(hi - lo), X.to_numpy(dtype=float)[lo:hi]])
        # (a) OLS
        b, *_ = np.linalg.lstsq(Z[obs], ys[obs], rcond=None)
        # (b) ARMA MLE on OLS residuals: the OLS + ARMA(residual) baseline
        arma, inner_ok, llf = self._fit_arma(ys - Z @ b, start=None)
        self.loglik_ols_arma_ = llf
        theta = np.concatenate([b, arma])
        data = np.column_stack([ys, Z])
        data[~obs] = np.nan
        outer_ok, it = False, 0
        for it in range(1, self.max_outer + 1):
            # (c) GLS: whiten y and Z with the fitted ARMA filter, re-estimate β
            ar, ma, s2 = self._split(arma)
            W, _ = arma_whiten(data, ar, ma, s2)
            b, *_ = np.linalg.lstsq(W[obs, 1:], W[obs, 0], rcond=None)
            # (b) ARMA MLE on the new residuals, warm-started
            arma, inner_ok, llf = self._fit_arma(ys - Z @ b, start=arma)
            new = np.concatenate([b, arma])
            change = np.linalg.norm(new - theta) / max(np.linalg.norm(theta), 1e-12)
            theta = new
            if change < self.tol:
                outer_ok = True
                break
        self.loglik_ = llf
        self.converged_ = bool(inner_ok and outer_ok)
        self.n_iter_ = it
        self.const_, self.beta_ = float(b[0]), np.asarray(b[1:], dtype=float)
        self.arma_params_ = arma
        ar, ma, s2 = self._split(arma)
        _, _, a_end, P_end = arma_whiten((ys - Z @ b)[:, None], ar, ma, s2, return_state=True)
        self._state_end = (a_end[:, 0], P_end)
        self.last_pos_ = int(pos[hi - 1])

    def predict(self, X: pd.DataFrame) -> Dist:
        X = X[self.input_columns_]
        steps = check_contiguous(X) - self.last_pos_
        ok = steps >= 1
        loc = np.full(len(X), np.nan)
        scale = np.full(len(X), np.nan)
        if ok.any():
            K = int(steps[ok].max())
            ar, ma, s2 = self._split(self.arma_params_)
            T, RQR, _ = _arma_ssm(ar, ma, s2)
            a, P = self._state_end  # predicted state for T + 1 given labels through T
            mean_err, var_err = np.empty(K), np.empty(K)
            for j in range(K):
                mean_err[j], var_err[j] = a[0], P[0, 0]
                a, P = T @ a, T @ P @ T.T + RQR
            k = steps[ok] - 1
            loc[ok] = self.const_ + X.to_numpy(dtype=float)[ok] @ self.beta_ + mean_err[k]
            scale[ok] = np.sqrt(var_err[k])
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


def _require_unwinsorized(X: pd.DataFrame) -> None:
    # REQ: SPEC-§1.2-06, SPEC-§8.2-01
    if X.attrs.get("prepare_X", {}).get("winsorized", True):
        raise ValueError("garch_t needs prepare_X(..., winsorize=False): its return series must not be clipped")


class GARCHT:
    """Constant mean + GARCH(p, q) with Student-t innovations on the Samsung daily log return (arch package).

    arch convention: ``p`` is the ARCH order, ``q`` the GARCH order. Forecast at row t (information through t):
    loc = h × daily mean; variance = sum of the 1..h-step-ahead variance forecasts; df = fitted ν.
    Approximation (named): the h-day sum of t-innovations is not exactly Student-t; it is approximated as a
    Student-t with the same ν and matched variance, scale = sqrt(var (ν - 2) / ν). ``dist_source="native"``.
    Input must come from ``prepare_X(..., winsorize=False)``: a volatility model fit to winsorized returns
    understates tail volatility, and GARCH-t is the fat-tail baseline (SPEC-§8.2-01).
    """

    # REQ: SPEC-§1.2-06, SPEC-§8.2-01 — train-fold standardization only, no winsorization of the return series
    name = "garch_t"
    dist_source = "native"
    winsorize_input = False

    def __init__(self, p: int, q: int, horizon: int | None = None):
        self.p, self.q = int(p), int(q)
        self.horizon = horizon

    def _model(self, z: np.ndarray):
        return arch_model(z, mean="Constant", vol="GARCH", p=self.p, q=self.q, dist="t", rescale=False)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.start_pos_ = int(check_contiguous(X)[0])
        _require_unwinsorized(X)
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

        The variance recursion is initialized by arch's backcast, which averages the block's first ~75
        squared returns. A block starting after the training start would let later returns shape its first
        rows' variance (future information), so the block must start at the fit block's first position.
        """
        pos = check_contiguous(X)
        if int(pos[0]) != self.start_pos_:
            raise ValueError(f"GARCH-t predict block must start at the training start position "
                             f"{self.start_pos_} (got {int(pos[0])})")
        _require_unwinsorized(X)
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
