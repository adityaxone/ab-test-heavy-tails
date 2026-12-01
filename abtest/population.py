"""Build a population of real (pre-period, test-period) revenue pairs per customer.

Source: UCI Online Retail II. For each "anchor" date (every 28 days through 2011),
every customer who bought anything in the previous 52 weeks is an eligible test
subject:

    x = revenue in the 8 weeks before the anchor   (CUPED covariate)
    y = revenue in the 4 weeks after the anchor    (the test metric)

Stacking the anchors gives ~51k pairs. The simulations draw customers from this
pool with replacement, so the metric's real shape (82% zeros, a few accounts
spending tens of thousands) is kept.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "online_retail_ii.csv.gz"
POP = DATA / "population.csv"


def load_transactions(path=RAW):
    df = pd.read_csv(path, parse_dates=["InvoiceDate"], dtype={"Invoice": str, "StockCode": str})
    df = df.drop_duplicates()
    df = df[df["StockCode"].str.match(r"^\d{5}[A-Za-z]{0,2}$") & df["Customer ID"].notna()]
    df = _drop_cancelled(df)
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
    return pd.DataFrame({"customer": df["Customer ID"].astype(int), "ts": df["InvoiceDate"],
                         "revenue": df["Quantity"] * df["Price"]})


def _drop_cancelled(df):
    """Drop each cancellation together with the latest earlier sale it reverses."""
    canc = df["Invoice"].str.startswith("C")
    sales, c = df[~canc].copy(), df[canc].copy()
    c["Quantity"] = -c["Quantity"]
    key = ["Customer ID", "StockCode", "Quantity"]
    sales = sales.sort_values("InvoiceDate", ascending=False)
    sales["k"] = sales.groupby(key).cumcount()
    c["k"] = c.groupby(key).cumcount()
    m = sales.merge(c[key + ["k"]], on=key + ["k"], how="left", indicator=True)
    return m[m["_merge"] == "left_only"].drop(columns=["k", "_merge"])


def build(tx, start="2010-12-06", end="2011-11-07", pre_weeks=8, test_weeks=4):
    rows = []
    for a in pd.date_range(start, end, freq="28D"):
        if a + pd.Timedelta(weeks=test_weeks) > tx["ts"].max():
            break
        hist = tx[(tx["ts"] >= a - pd.Timedelta(weeks=52)) & (tx["ts"] < a)]
        pre = tx[(tx["ts"] >= a - pd.Timedelta(weeks=pre_weeks)) & (tx["ts"] < a)].groupby("customer")["revenue"].sum()
        post = tx[(tx["ts"] >= a) & (tx["ts"] < a + pd.Timedelta(weeks=test_weeks))].groupby("customer")["revenue"].sum()
        ids = pd.Index(hist["customer"].unique(), name="customer")
        rows.append(pd.DataFrame({"customer": ids, "anchor": a,
                                  "x": pre.reindex(ids).fillna(0).to_numpy(),
                                  "y": post.reindex(ids).fillna(0).to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def load_population():
    return pd.read_csv(POP, parse_dates=["anchor"])
