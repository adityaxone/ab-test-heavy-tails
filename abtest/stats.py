"""Test statistics and stopping rules, computed at every interim look at once.

All functions take cumulative sufficient statistics shaped (n_sims, n_looks) and
return arrays of the same shape, so a whole Monte-Carlo study is a few array ops.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as st


# ------------------------------------------------------------------ estimators


def _moments(s):
    n = s["n"]
    mx, my = s["sx"] / n, s["sy"] / n
    vx = (s["sxx"] - n * mx**2) / (n - 1)
    vy = (s["syy"] - n * my**2) / (n - 1)
    cxy = (s["sxy"] - n * mx * my) / (n - 1)
    return n, mx, my, vx, vy, cxy


def difference(a, b, cuped: bool = False):
    """Estimated difference in mean revenue (B - A) and its variance.

    With ``cuped=True`` the in-experiment metric is adjusted by the pre-experiment
    covariate, y_adj = y - theta * (x - mean(x)), with theta pooled across arms (Deng et al., 2013).
    Randomisation makes the pre-period means are equal in expectation, so the estimate stays unbiased while its
    variance shrinks by roughly a factor (1 - corr(x, y)^2).
    """
    na, mxa, mya, vxa, vya, ca = _moments(a)
    nb, mxb, myb, vxb, vyb, cb = _moments(b)
    if not cuped:
        return myb - mya, vya / na + vyb / nb
    theta = (ca + cb) / (vxa + vxb)
    diff = (myb - mya) - theta * (mxb - mxa)
    va = vya - 2 * theta * ca + theta**2 * vxa
    vb = vyb - 2 * theta * cb + theta**2 * vxb
    return diff, va / na + vb / nb


def z_scores(a, b, cuped: bool = False):
    diff, var = difference(a, b, cuped)
    return diff / np.sqrt(var)


# ------------------------------------------------------------------ boundaries


def fixed_horizon(z, alpha=0.05):
    """Look once, at the planned end."""
    reject = np.zeros_like(z, dtype=bool)
    reject[:, -1] = np.abs(z[:, -1]) >= st.norm.ppf(1 - alpha / 2)
    return reject


def naive_peeking(z, alpha=0.05):
    """Look every day with the fixed-horizon threshold. Not valid, included for comparison."""
    return np.abs(z) >= st.norm.ppf(1 - alpha / 2)


def bonferroni(z, alpha=0.05):
    k = z.shape[1]
    return np.abs(z) >= st.norm.ppf(1 - alpha / (2 * k))


def obrien_fleming_constant(k: int, alpha: float = 0.05, n_paths: int = 400_000, seed: int = 1) -> float:
    """Constant c for O'Brien-Fleming boundaries |Z_j| >= c * sqrt(K/j) with K equally spaced looks.

    Under H0, the score S_j = Z_j * sqrt(j) is a Gaussian random walk, so the boundary is
    a constant on |S_j|: reject if max_j |S_j| >= c * sqrt(K). Solved by Monte Carlo.
    """
    rng = np.random.default_rng(seed)
    walk_max = np.zeros(n_paths)
    s = np.zeros(n_paths)
    for _ in range(k):
        s += rng.standard_normal(n_paths)
        np.maximum(walk_max, np.abs(s), out=walk_max)
    return float(np.quantile(walk_max, 1 - alpha) / np.sqrt(k))


def obrien_fleming(z, alpha=0.05, c: float | None = None):
    k = z.shape[1]
    c = obrien_fleming_constant(k, alpha) if c is None else c
    looks = np.arange(1, k + 1)
    return np.abs(z) >= c * np.sqrt(k / looks)


def msprt_lambda(diff, var, tau):
    """Mixture SPRT likelihood ratio with a N(0, tau^2) prior on the effect (Johari et al., 2017).

    L = sqrt(V / (V + tau^2)) * exp(tau^2 * d^2 / (2 V (V + tau^2)))

    where d is the estimated difference and V its variance.

    Rejecting when L >= 1/alpha keeps the false-positive rate <= alpha no matter how often you
    look, or when you stop (an always-valid test).
    """
    return np.sqrt(var / (var + tau**2)) * np.exp(tau**2 * diff**2 / (2 * var * (var + tau**2)))


def msprt(diff, var, tau, alpha=0.05):
    return msprt_lambda(diff, var, tau) >= 1 / alpha


# ------------------------------------------------------------------ summaries


def first_rejection(reject: np.ndarray) -> np.ndarray:
    """Index (1-based look) of the first rejection, or 0 if never rejected."""
    any_ = reject.any(axis=1)
    return np.where(any_, reject.argmax(axis=1) + 1, 0)


def summarise(reject: np.ndarray) -> dict[str, float]:
    k = reject.shape[1]
    stop = first_rejection(reject)
    rejected = stop > 0
    duration = np.where(rejected, stop, k)
    return {
        "reject_rate": float(rejected.mean()),
        "mean_stop_day_if_rejected": float(stop[rejected].mean()) if rejected.any() else float("nan"),
        "expected_duration_days": float(duration.mean()),
    }


def sample_size_per_arm(sd: float, delta: float, alpha=0.05, power=0.8, variance_reduction: float = 0.0) -> float:
    """Classic two-sample z-test sample size, optionally after CUPED variance reduction."""
    z = st.norm.ppf(1 - alpha / 2) + st.norm.ppf(power)
    return float(2 * z**2 * sd**2 * (1 - variance_reduction) / delta**2)
