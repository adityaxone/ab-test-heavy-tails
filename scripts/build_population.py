"""python scripts/build_population.py  ->  data/population.csv"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from abtest.population import POP, build, load_transactions  # noqa: E402

if __name__ == "__main__":
    pop = build(load_transactions())
    pop.to_csv(POP, index=False)
    print(f"{len(pop)} customer-windows, {pop['anchor'].nunique()} anchors, {pop['customer'].nunique()} customers")
