# A/B testing on revenue when a few customers spend most of it

What happens to peeking, sequential tests and CUPED when the metric is real wholesale revenue rather than a nicely behaved simulation?

The data is customer revenue from [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii). For 13 anchor dates in 2011, every customer active in the previous year gives one pair: revenue in the 8 weeks before the anchor (`x`) and in the 4 weeks after (`y`). That makes 55,666 pairs. Simulated experiments draw customers from this pool: 76 per arm per day for 28 days, which is roughly the retailer's whole active base split in two, with a look at the results every day.

The metric is nasty: 81% of customers spend nothing in a 4-week window, the top 1% account for 39% of revenue, and the coefficient of variation is 6.7.

## Results

**False positive rate under A/A tests** (5,000 simulated tests each, nominal 5%):

| | raw revenue | capped at 99th pct | capped + CUPED |
|---|---|---|---|
| Fixed horizon, one look | 3.8% | 5.1% | 4.9% |
| Naive daily peeking | 21.9% | 28.4% | 28.3% |
| Bonferroni, daily | 0.5% | 1.6% | 1.6% |
| O'Brien-Fleming, daily | 3.3% | 5.6% | 5.1% |
| mSPRT, daily | 0.1% | 1.0% | 1.1% |

- Peeking every day still gives 22-28% false positives.
- On raw revenue the valid methods are **conservative**. The z-statistic has lighter tails than a normal because a big customer inflates both the difference and the variance estimate. It's worst early in the test: 3.3% at day 3.
- Capping revenue at the 99th percentile (GBP 1,725, set from historical data) brings the error rates back to nominal.

**Power** (fixed horizon, % of tests that detect the lift):

| true lift | raw | raw + CUPED | capped | capped + CUPED |
|---|---|---|---|---|
| +10% | 6 | 9 | 14 | 17 |
| +30% | 29 | 42 | 71 | 82 |
| +50% | 57 | 75 | 96 | 99 |
| +75% | 82 | 92 | 100 | 100 |

Even using the whole customer base, a 4-week revenue test only reliably detects very large effects: about +75% on raw revenue, and about +30% with capping and CUPED. mSPRT on raw revenue is nearly useless, with 39% power when revenue doubles.

O'Brien-Fleming keeps nearly all the fixed-horizon power and stops early: a +50% effect is called after about 15 days instead of 28, with capping and CUPED.

![power](figures/power.png)

![z distribution](figures/z_distribution.png)

## Caveats

- The treatment effect is simulated as a proportional lift on every customer. Real effects are rarely that uniform.
- Capping changes what you measure. A change that only affects the largest accounts would mostly be capped away.
- Resampling with replacement from 55k pairs assumes customers are independent. Repeat customers across anchors make the pool less diverse than it looks.

## Layout

```
abtest/population.py     cleaning + (pre, test) revenue pairs per customer
abtest/simulate.py       resampling simulator, keeps cumulative sufficient statistics
abtest/stats.py          plain and CUPED estimators; fixed, naive, Bonferroni, O'Brien-Fleming, mSPRT
scripts/                 download_data.py, build_population.py, run_simulations.py
notebooks/analysis.ipynb the analysis, figures, and the z-distribution check
results/                 simulation output (csv)
```

## Running

```
pip install -r requirements.txt
python scripts/download_data.py
python scripts/build_population.py
python scripts/run_simulations.py   # ~10 seconds
pytest
```

References: Deng et al. (2013) on CUPED; Johari et al. (2017) on mSPRT and always-valid p-values; O'Brien & Fleming (1979).
