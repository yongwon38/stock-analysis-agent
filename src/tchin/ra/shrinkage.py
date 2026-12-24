"""Out-of-fold shrinkage of the correction (RA-SPEC §4.1, §9)."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def fit_shrinkage(error: NDArray[np.float64], correction: NDArray[np.float64],
                  eta: float = 0.0) -> float:
    """Scalar calibration on point-in-time OOF predictions only."""
    if error.shape != correction.shape or eta < 0:
        raise ValueError("shape mismatch or negative eta")
    finite = np.isfinite(error) & np.isfinite(correction)
    e, d = error[finite], correction[finite]
    denominator = float(d @ d) + eta
    return float(np.clip((e @ d) / denominator, 0.0, 1.0)) if denominator > 0 else 0.0


def eta_for(correction: NDArray[np.float64], h: int) -> float:
    """The fixed rule of configs/ra_tchin.yaml: h x mean square of the correction (overlapping labels)."""
    d = correction[np.isfinite(correction)]
    return float(h * np.mean(d ** 2)) if d.size else 0.0


def fit_joint(error: NDArray[np.float64], linear: NDArray[np.float64], chin: NDArray[np.float64],
              eta_l: float = 0.0, eta_c: float = 0.0) -> tuple[float, float]:
    """Joint ridge for both branches constrained to [0, 1]^2; never two separate fits added up.

    The objective is a convex quadratic, so the optimum is the interior solution or lies on an edge.
    """
    if not error.shape == linear.shape == chin.shape or min(eta_l, eta_c) < 0:
        raise ValueError("shape mismatch or negative eta")
    ok = np.isfinite(error) & np.isfinite(linear) & np.isfinite(chin)
    e, a, c = error[ok], linear[ok], chin[ok]
    aa, cc, ac, ea, ec = a @ a + eta_l, c @ c + eta_c, a @ c, e @ a, e @ c

    def risk(x: float, y: float) -> float:
        return x * x * aa + y * y * cc + 2 * x * y * ac - 2 * x * ea - 2 * y * ec

    def edge(num: float, den: float) -> float:
        return float(np.clip(num / den, 0.0, 1.0)) if den > 0 else 0.0

    points = [(0.0, 0.0)]
    det = aa * cc - ac * ac
    if det > 1e-12 * max(aa * cc, 1e-300):
        x, y = (ea * cc - ec * ac) / det, (ec * aa - ea * ac) / det
        if 0 <= x <= 1 and 0 <= y <= 1:
            points.append((float(x), float(y)))
    for f in (0.0, 1.0):
        points += [(f, edge(ec - f * ac, cc)), (edge(ea - f * ac, aa), f)]
    return min(points, key=lambda p: risk(*p))


def fit_staged(error: NDArray[np.float64], linear: NDArray[np.float64], chin: NDArray[np.float64],
               eta_l: float = 0.0, eta_c: float = 0.0) -> tuple[float, float]:
    """Staged residual: the linear branch first, then CHIN on what the shrunken linear branch leaves."""
    lam_l = fit_shrinkage(error, linear, eta_l)
    return lam_l, fit_shrinkage(error - lam_l * linear, chin, eta_c)
