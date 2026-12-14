"""Score two famous stars from the light curves already on disk, for the report page.

Not part of training: Kepler-10 is a confirmed planet host and Boyajian's star has no
class here, so both are out-of-sample demonstrations. Uses every cached quarter and the
same quarter-voting rule as train.py.

Run after train.py:
  .venv/bin/python experiments/famous_stars.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
import features as F  # noqa: E402
import train as T  # noqa: E402

ROOT = Path(__file__).parent.parent
DATA, REPORT = ROOT / "data", ROOT / "report"


def score(kic, model):
    files = sorted((DATA / "lcq").glob(f"{kic}_*.npz"))
    if not files:
        print(f"KIC {kic}: no cached quarters, skipped")
        return None
    rows = pd.DataFrame([{"file": f.stem, "kic": kic, "quarter": int(np.load(f)["quarter"]),
                          **F.features(*F.clean(f))} for f in files])
    rows = T.add_star_context(rows)
    P = T.star_proba(model, rows, list(model.feature_names_in_), [kic]).iloc[0]
    pred = str(P.idxmax())
    clearest = rows.loc[rows.bls_snr.idxmax()]
    out = {"kic": kic, "n_quarters": len(rows), "pred": pred, "p_pred": round(float(P[pred]), 4),
           "p_planet": round(float(P.get("planet", 0)), 4), "period": round(float(10 ** clearest.bls_log_period), 4),
           "probabilities": {k: round(float(v), 4) for k, v in P.sort_values(ascending=False).items()}}
    print(out)
    return out


def main():
    model = joblib.load(DATA / "model.joblib")
    out = [r for kic in (11904151, 8462852) if (r := score(kic, model))]
    (REPORT / "famous.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
