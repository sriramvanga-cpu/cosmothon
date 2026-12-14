"""Fast, no-network checks of the pipeline on cached data.

Run: .venv/bin/python smoke_test.py

This is deliberately small: it does not train a model or download anything. It checks
that the feature code and its self-test still work, that the cached feature table and
model are compatible, that the star-context and quarter-voting paths run, and that the
report/metrics files have the expected shape.
"""
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA, REPORT = ROOT / "data", ROOT / "report"


def main():
    print("1/6 feature self-test")
    subprocess.run([sys.executable, str(ROOT / "features.py")], check=True)

    import features as F
    import train as T
    from fetch_data import LCQ

    print("2/6 cache and labels")
    assert T.CACHE.exists(), f"missing feature cache {T.CACHE}"
    feats = pd.read_csv(T.CACHE, nrows=5)
    assert {"file", "kic", "quarter", "ingress_frac", "odd_even", "secondary"} <= set(feats.columns)
    labels = pd.read_csv(DATA / "labels.csv")
    assert {"kic", "label"} <= set(labels.columns)
    assert labels.kic.is_unique, "labels.csv has duplicate KIC rows"

    print("3/6 cached quarter -> features -> star context")
    kic = int(labels[labels.label == "planet"].kic.iloc[0])
    files = sorted(LCQ.glob(f"{kic}_*.npz"))[:2]
    assert files, f"no cached quarters for KIC {kic}"
    rows = pd.DataFrame([{"file": p.stem, "kic": kic, "quarter": int(np.load(p)["quarter"]),
                          **F.features(*F.clean(p))} for p in files])
    rows = T.add_star_context(rows)
    assert {"ls_period_repeats", "bls_period_repeats"} <= set(rows.columns)
    assert np.allclose(T.repeats(np.log10([10, 10.5, 5, 3.3]), 0.08), [2 / 3, 2 / 3, 2 / 3, 0])

    print("4/6 model -> quarter voting")
    model = joblib.load(DATA / "model.joblib")
    assert len(model.feature_names_in_) >= 21, model.feature_names_in_
    expected = set(rows.columns) - {"file", "kic", "quarter"}
    assert set(model.feature_names_in_) == expected, (set(model.feature_names_in_) - expected, expected - set(model.feature_names_in_))
    assert set(model.classes_) == set(T.CLASSES), (model.classes_, T.CLASSES)
    P = pd.DataFrame(model.predict_proba(rows[model.feature_names_in_]), columns=model.classes_, index=[kic] * len(rows))
    proba = T.combine_quarters(P).iloc[0]
    assert abs(proba.sum() - 1) < 1e-6, proba.sum()
    assert proba.idxmax() in T.CLASSES

    print("5/6 report/metrics shape")
    metrics = json.loads((REPORT / "metrics.json").read_text())
    for key in ("n_stars", "n_quarters", "test_scores", "test_confusion", "per_class",
                "test_ci95", "test_confidence", "test_calibration", "test_quiet_rotation"):
        assert key in metrics, f"metrics.json missing {key}"
    assert "n_features" in metrics and "labels_sha1" in metrics
    assert int(metrics["n_features"]) == len(model.feature_names_in_)
    cand = pd.read_csv(REPORT / "candidates.csv")
    assert {"kic", "pred", "p_planet", "margin", "uncertain"} <= set(cand.columns)
    page = (REPORT / "index.html").read_text()
    for marker in ('data-metric="acc_pct"', "<!-- stats:start -->", "<!-- perclass:start -->"):
        assert marker in page, f"report/index.html missing {marker}"
    assert (REPORT / "index.html").exists()
    assert (REPORT / "confusion.png").exists()

    print("6/6 requirements, plan and report updater")
    assert (ROOT / "requirements.txt").exists()
    assert (ROOT / "PLAN.md").exists()
    assert (ROOT / "report_page.py").exists()
    print("smoke test ok")


if __name__ == "__main__":
    main()
