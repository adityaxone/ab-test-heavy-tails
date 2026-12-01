"""Download UCI Online Retail II (~45 MB) and convert both Excel sheets to one csv.gz.

    python scripts/download_data.py
"""
import io
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from abtest.population import RAW  # noqa: E402

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"

if __name__ == "__main__":
    RAW.parent.mkdir(exist_ok=True)
    print("downloading", URL)
    with zipfile.ZipFile(io.BytesIO(urlopen(URL).read())) as z:
        with z.open("online_retail_II.xlsx") as f:
            sheets = pd.read_excel(f, sheet_name=None)  # two sheets: 2009-10 and 2010-11
    pd.concat(sheets.values(), ignore_index=True).to_csv(RAW, index=False)
    print("wrote", RAW)
