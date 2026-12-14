"""Refresh the dispositions of the 40 unconfirmed KOIs the model was asked to classify.

The candidates were sampled from CANDIDATE rows at data-build time. This fetches the
current NASA Exoplanet Archive cumulative table and records whether any disposition has
changed, so the blind-candidate section of the report can be scored or at least dated.

Run: .venv/bin/python experiments/check_candidates.py
"""
import io
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
DATA, OUT = ROOT / "data", ROOT / "report"


def main():
    cand = pd.read_csv(OUT / "candidates.csv")
    ids = ",".join(str(int(k)) for k in cand.kic)
    q = ("select kepid,kepoi_name,koi_disposition,koi_period,koi_model_snr from cumulative "
         f"where kepid in ({ids})")
    url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?format=csv&query=" + urllib.parse.quote(q)
    with urllib.request.urlopen(url, timeout=180) as r:
        live = pd.read_csv(io.BytesIO(r.read()))
    live = live.sort_values("koi_model_snr", ascending=False).drop_duplicates("kepid")
    out = cand.merge(live, left_on="kic", right_on="kepid", how="left", suffixes=("", "_live"))
    out.to_csv(OUT / "candidate_dispositions.csv", index=False)
    print("live dispositions:")
    print(out.koi_disposition.value_counts(dropna=False).to_string())
    changed = out[out.koi_disposition != "CANDIDATE"]
    if len(changed):
        print("\nchanged since the candidate sample:")
        print(changed[["kepid", "kepoi_name", "koi_disposition", "pred", "p_planet"]].to_string(index=False))
    else:
        print("\nall 40 still have disposition CANDIDATE in the live cumulative table")


if __name__ == "__main__":
    main()
