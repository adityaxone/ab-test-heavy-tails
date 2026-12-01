import numpy as np
import pandas as pd
import pytest

from abtest.population import build
from abtest.simulate import simulate
from abtest.stats import difference, msprt_lambda, obrien_fleming_constant, summarise


def _stats(x, y):
    f = lambda v: np.array([[float(v)]])
    return {"n": f(len(x)), "sx": f(x.sum()), "sy": f(y.sum()), "sxx": f((x * x).sum()),
            "syy": f((y * y).sum()), "sxy": f((x * y).sum())}


def test_cuped_matches_ols_adjustment():
    rng = np.random.default_rng(0)
    xa, xb = rng.normal(10, 3, 4000), rng.normal(10, 3, 4000)
    ya, yb = xa + rng.normal(0, 1, 4000), xb + 0.5 + rng.normal(0, 1, 4000)
    d, v = difference(_stats(xa, ya), _stats(xb, yb), cuped=True)
    x, y, t = np.r_[xa, xb], np.r_[ya, yb], np.r_[np.zeros(4000), np.ones(4000)]
    beta = np.linalg.lstsq(np.column_stack([np.ones_like(x), t, x - x.mean()]), y, rcond=None)[0]
    assert d[0, 0] == pytest.approx(beta[1], abs=0.01)
    assert v[0, 0] < difference(_stats(xa, ya), _stats(xb, yb))[1][0, 0] / 5


def test_obf_constants_match_published_values():
    assert obrien_fleming_constant(2) == pytest.approx(1.977, abs=0.01)
    assert obrien_fleming_constant(5) == pytest.approx(2.040, abs=0.01)


def test_msprt_lambda_and_summary():
    assert float(msprt_lambda(0.0, 1e12, 1.0)) == pytest.approx(1.0)
    s = summarise(np.array([[False, True], [False, False]]))
    assert s["reject_rate"] == 0.5 and s["expected_duration_days"] == 2.0  # stops at look 2, or runs both looks


def test_simulate_caps_and_accumulates():
    x = np.array([0.0, 1.0, 1000.0])
    y = np.array([0.0, 2.0, 5000.0])
    sims = simulate(x, y, 10, days=3, per_day=50, cap=(10.0, 20.0), seed=0)
    assert np.all(np.diff(sims["A"]["n"], axis=1) == 50)
    # nobody can exceed the cap, so mean y per customer <= 20
    assert np.all(sims["A"]["sy"] / sims["A"]["n"] <= 20)


def test_population_windows():
    tx = pd.DataFrame({
        "customer": [1, 1, 2, 3, 4],
        "ts": pd.to_datetime(["2011-01-10", "2011-02-10", "2010-06-01", "2011-02-15", "2011-04-01"]),
        "revenue": [100.0, 50.0, 30.0, 999.0, 1.0],  # customer 4 only extends the data past the window
    })
    pop = build(tx, start="2011-02-07", end="2011-02-07", pre_weeks=8, test_weeks=4)
    pop = pop.set_index("customer")
    assert set(pop.index) == {1, 2}           # customer 3 had no purchase before the anchor
    assert pop.loc[1, "x"] == 100 and pop.loc[1, "y"] == 50
    assert pop.loc[2, "x"] == 0 and pop.loc[2, "y"] == 0
