"""Run all simulations and write results/*.csv.  python scripts/run_simulations.py  (~3 min)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from abtest.population import load_population  # noqa: E402
from abtest.simulate import simulate  # noqa: E402
from abtest.stats import (  # noqa: E402
    bonferroni, difference, fixed_horizon, msprt, naive_peeking, obrien_fleming,
    obrien_fleming_constant, summarise,
)

DAYS, PER_DAY, ALPHA = 28, 76, 0.05
N_AA, N_AB = 5000, 2000
LIFTS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
OUT = ROOT / "results"


def rules(d, v, tau, c):
    z = d / np.sqrt(v)
    return {"fixed": fixed_horizon(z, ALPHA), "naive": naive_peeking(z, ALPHA), "bonferroni": bonferroni(z, ALPHA),
            "obf": obrien_fleming(z, ALPHA, c=c), "msprt": msprt(d, v, tau, ALPHA)}


def evaluate(sims, tau, c):
    rows = []
    for cuped in (False, True):
        d, v = difference(sims["A"], sims["B"], cuped)
        for method, rej in rules(d, v, tau, c).items():
            rows.append({"cuped": cuped, "method": method, **summarise(rej)})
    return rows


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    pop = load_population()
    x, y = pop["x"].to_numpy(), pop["y"].to_numpy()
    cap = (float(np.quantile(x, 0.99)), float(np.quantile(y, 0.99)))
    c = obrien_fleming_constant(DAYS, ALPHA)
    metrics = {"raw": None, "capped": cap}
    taus = {"raw": 0.2 * y.mean(), "capped": 0.2 * np.minimum(y, cap[1]).mean()}

    aa, power = [], []
    for name, cp in metrics.items():
        sims = simulate(x, y, N_AA, DAYS, PER_DAY, 0.0, cp, seed=1)
        aa += [{"metric": name, **r} for r in evaluate(sims, taus[name], c)]
        for i, lift in enumerate(LIFTS):
            sims = simulate(x, y, N_AB, DAYS, PER_DAY, lift, cp, seed=100 + i)
            power += [{"metric": name, "lift": lift, **r} for r in evaluate(sims, taus[name], c)]
            print(name, f"lift {lift:.0%} done")

    # naive peeking: false positives vs number of looks (capped metric, plain)
    sims = simulate(x, y, N_AA, DAYS, PER_DAY, 0.0, cap, seed=2)
    d, v = difference(sims["A"], sims["B"])
    z = d / np.sqrt(v)
    looks = []
    for k in (1, 2, 4, 7, 14, 28):
        cols = np.round(np.linspace(DAYS / k, DAYS, k)).astype(int) - 1
        looks.append({"looks": k, "fpr": float((np.abs(z[:, cols]) >= 1.959964).any(axis=1).mean())})

    # a sample of A/A z-paths for plotting
    pd.DataFrame(z[:40]).to_csv(OUT / "aa_paths_capped.csv", index=False)
    pd.DataFrame(aa).to_csv(OUT / "aa.csv", index=False)
    pd.DataFrame(power).to_csv(OUT / "power.csv", index=False)
    pd.DataFrame(looks).to_csv(OUT / "naive_by_looks.csv", index=False)
    meta = {"days": DAYS, "per_day_per_arm": PER_DAY, "n_per_arm": DAYS * PER_DAY, "n_aa": N_AA, "n_ab": N_AB,
            "cap_x": cap[0], "cap_y": cap[1], "obf_c": c, "tau_raw": taus["raw"], "tau_capped": taus["capped"],
            "population_rows": len(pop)}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
