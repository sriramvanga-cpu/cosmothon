"""Classify any Kepler star with the v2 star-level ensemble.

Run: .venv/bin/python overhaul/predict_v2.py 11904151

Every cached quarter is featurized, aggregated into one star-level row, combined
with out-of-fold quarter probabilities from the bundled quarter model, and scored
by the same three-model soft ensemble used in overhaul/train_v2.py.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "overhaul"))
import features as F  # noqa: E402
import train as T  # noqa: E402
import v2lib as L  # noqa: E402
from fetch_data import LCQ, download_quarter, list_quarters  # noqa: E402

HERE = Path(__file__).parent
MODEL = HERE / "model.joblib"


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: predict_v2.py KIC")
    kic = int(sys.argv[1])
    quarters = list_quarters(kic)
    if not quarters:
        sys.exit(f"No Kepler long-cadence light curve for KIC {kic} (or the archive could not be reached).")
    LCQ.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        got = [ts for ts, ok in zip(quarters, pool.map(download_quarter, [(kic, ts) for ts in quarters])) if ok]
    if not got:
        sys.exit(f"Could not download any quarter for KIC {kic}.")

    bundle = joblib.load(MODEL)
    x = pd.DataFrame([F.features(*F.clean(LCQ / f"{kic}_{ts}.npz")) for ts in got]).assign(kic=kic)
    x = T.add_star_context(x)  # periods that repeat across quarters, as in training
    qcols = bundle["quarter_cols"]
    qmodel = bundle["quarter_model"]

    P = pd.DataFrame(qmodel.predict_proba(x[qcols]), columns=qmodel.classes_, index=x.kic.values)
    star = L._agg(x, qcols)
    stack = L.aggregate_proba(P)
    A = star.reindex(columns=bundle["base_star_cols"])
    S = stack.reindex(columns=bundle["stack_cols"])
    As = A.join(S, how="left").reindex(columns=bundle["star_cols"])

    m15, m31, m63 = bundle["models"]["hgb15"], bundle["models"]["hgb31"], bundle["models"]["hgb63"]
    p15 = pd.DataFrame(m15.predict_proba(As), columns=m15.classes_, index=As.index)
    p31 = pd.DataFrame(m31.predict_proba(As), columns=m31.classes_, index=As.index)
    p63 = pd.DataFrame(m63.predict_proba(A), columns=m63.classes_, index=As.index)
    proba = ((p15 + p31 + p63) / 3).iloc[0].reindex(bundle["classes"])

    clearest = x.loc[x.bls_snr.idxmax()]
    print(f"KIC {kic}: {len(got)} quarters; clearest dip every {10 ** clearest.bls_log_period:.4f} d "
          f"(S/N {clearest.bls_snr:.0f}); typical periodogram period {10 ** x.ls_log_period.median():.4f} d")
    for cls, p in proba.sort_values(ascending=False).items():
        print(f"  {cls:17s} {p:.2f}")
    p_planet = float(proba.get("planet", 0.0))
    if p_planet > 0.5:
        print("  verdict: planet candidate")


if __name__ == "__main__":
    main()
