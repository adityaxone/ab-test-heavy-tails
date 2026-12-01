"""Resampling simulator: many A/B tests drawn from the real customer population.

Each simulated test enrols ``per_day`` customers per arm per day for ``days`` days,
drawn with replacement from the population. Arm B's test-period revenue is
multiplied by (1 + lift). Only cumulative sufficient statistics are kept, so
every interim look can be evaluated at once.

``cap`` winsorises x and y at fixed thresholds (set from historical data, before
the test), which is how you'd do it in practice.
"""

import numpy as np

KEYS = ("n", "sx", "sy", "sxx", "syy", "sxy")


def simulate(x, y, n_sims, days=28, per_day=85, lift=0.0, cap=None, seed=0, chunk=200):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    out = {arm: {k: np.empty((n_sims, days)) for k in KEYS} for arm in "AB"}
    for s in range(0, n_sims, chunk):
        m = min(chunk, n_sims - s)
        for arm, l in (("A", 0.0), ("B", lift)):
            idx = rng.integers(0, len(y), (m, days, per_day))
            xs, ys = x[idx], y[idx] * (1 + l)
            if cap is not None:
                xs, ys = np.minimum(xs, cap[0]), np.minimum(ys, cap[1])
            daily = {"n": np.full((m, days), float(per_day)), "sx": xs.sum(2), "sy": ys.sum(2),
                     "sxx": (xs * xs).sum(2), "syy": (ys * ys).sum(2), "sxy": (xs * ys).sum(2)}
            for k in KEYS:
                out[arm][k][s:s + m] = np.cumsum(daily[k], axis=1)
    return out
