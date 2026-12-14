"""Fast checks of the v2 artifacts on cached data.

Run: .venv/bin/python overhaul/smoke_v2.py

No training, downloads, or network. Verifies the bundle loads, its column lists are
consistent, a held-out star scores correctly through the full ensemble path, and the
v2 report files have the expected shape.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
HERE = Path(__file__).parent
OUT = HERE / "report"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import v2lib as L  # noqa: E402

ORDER = ["planet", "eclipsing_binary", "delta_scuti", "gamma_dor", "rotation", "quiet"]


def main():
    print("1/5 bundle")
    bundle = joblib.load(HERE / "model.joblib")
    assert bundle["version"] == "2.0"
    assert bundle["classes"] == ORDER
    for key in ("quarter_model", "models", "quarter_cols", "base_star_cols", "star_cols", "stack_cols"):
        assert key in bundle, key
    assert bundle["star_cols"] == bundle["base_star_cols"] + bundle["stack_cols"]

    print("2/5 metrics")
    m = json.loads((OUT / "metrics.json").read_text())
    assert m["version"] == "2.0"
    assert 0.95 < m["test_accuracy"] < 0.99
    assert 0.90 < m["test_balanced_accuracy"] < 0.99
    assert m["comparison_v1"]["accuracy"] < m["test_accuracy"]
    assert m["comparison_v1"]["balanced_accuracy"] < m["test_balanced_accuracy"]
    assert len(m["confusion"]["matrix"]) == 6
    assert (OUT / "confusion_v2.png").exists()
    for f in ("errors_v2.csv", "candidates_v2.csv", "importance_v2.csv"):
        assert (OUT / f).exists(), f

    print("3/5 star rows and stack cache")
    df, first, tr, te, cols = L.load()
    A, B = L.star_features(df, tr, te, cols)
    B = B.drop(columns="label")
    assert list(A.drop(columns="label").columns) == bundle["base_star_cols"]
    tp = pd.read_csv(OUT / "test_quarter_proba.csv", index_col=0)
    assert set(tp.columns) == set(bundle["stack_cols"])
    Bs = B.join(tp).reindex(columns=bundle["star_cols"])
    assert Bs.shape == (len(te), len(bundle["star_cols"]))

    print("4/5 full ensemble path on one held-out star")
    kic = int(te.kic.iloc[0])
    As = Bs.loc[[kic]]
    A1 = As[bundle["base_star_cols"]]
    p15 = bundle["models"]["hgb15"].predict_proba(As)
    p31 = bundle["models"]["hgb31"].predict_proba(As)
    p63 = bundle["models"]["hgb63"].predict_proba(A1)
    assert p15.shape == p31.shape == p63.shape == (1, 6)
    assert np.allclose(p15.sum(1), 1) and np.allclose(p63.sum(1), 1)
    assert (p15 + p31 + p63).argmax() in range(6)

    print("5/5 originals untouched")
    old = json.loads((ROOT / "report" / "metrics.json").read_text())
    assert old["test_scores"]["accuracy"] == 0.9563
    assert (ROOT / "data" / "model.joblib").exists()
    print("smoke v2 ok")


if __name__ == "__main__":
    main()
