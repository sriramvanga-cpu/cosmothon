"""Classify any Kepler star from every quarter of its light curve:  .venv/bin/python predict.py 11904151"""
import sys
from concurrent.futures import ThreadPoolExecutor

import joblib
import pandas as pd

import features as F
import train as T
from fetch_data import LCQ, download_quarter, list_quarters

kic = int(sys.argv[1])
quarters = list_quarters(kic)
if not quarters:
    sys.exit(f"No Kepler long-cadence light curve for KIC {kic} (or the archive could not be reached).")
LCQ.mkdir(parents=True, exist_ok=True)
with ThreadPoolExecutor(8) as pool:
    got = [ts for ts, ok in zip(quarters, pool.map(download_quarter, [(kic, ts) for ts in quarters])) if ok]
model = joblib.load(LCQ.parent / "model.joblib")
x = pd.DataFrame([F.features(*F.clean(LCQ / f"{kic}_{ts}.npz")) for ts in got]).assign(kic=kic)
x = T.add_star_context(x)  # do this star's periods come back quarter after quarter (as in training)
P = pd.DataFrame(model.predict_proba(x[model.feature_names_in_]), columns=model.classes_, index=[kic] * len(x))
proba = T.combine_quarters(P).iloc[0]  # every quarter votes, by the same rule as in training
clearest = x.loc[x.bls_snr.idxmax()]
print(f"KIC {kic}: {len(got)} quarters; clearest dip every {10 ** clearest.bls_log_period:.4f} d "
      f"(S/N {clearest.bls_snr:.0f}); typical periodogram period {10 ** x.ls_log_period.median():.4f} d")
for cls, p in proba.sort_values(ascending=False).items():
    print(f"  {cls:17s} {p:.2f}")
