"""Pair specialists on top of the star-level multiclass model."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).parent))
import v2lib as L  # noqa: E402

OUT = Path(__file__).parent / "report"
CFG = dict(max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, learning_rate=0.05, max_iter=700)
PAIRS = [("planet", "eclipsing_binary"), ("delta_scuti", "gamma_dor"), ("rotation", "quiet")]


def fit_pair(X, y, pair):
    m = y.isin(pair)
    clf = HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False,
                                         random_state=0, **CFG)
    clf.fit(X[m], y[m])
    return clf, clf.classes_


def main():
    df, first, tr, te, cols = L.load()
    A, B = L.star_features(df, tr, te, cols)
    y = A.pop("label")
    yt = B.pop("label")
    A = A.join(pd.read_csv(OUT / "oof_quarter.csv", index_col=0))
    B = B.join(pd.read_csv(OUT / "test_quarter_proba.csv", index_col=0))
    P = pd.read_csv(OUT / "proba_hgb31_stack.csv", index_col=0)
    base = P.idxmax(1)
    print("base", L.eval_pred(yt, base, yt.index))
    specs = {}
    for pair in PAIRS:
        clf, cls = fit_pair(A, y, pair)
        specs[pair] = (clf, cls)
        print("fit", pair, cls)
    rows = []
    for pair, (clf, cls) in specs.items():
        p0 = clf.predict_proba(B)[:, list(cls).index(pair[0])]
        for rule in ("top1", "top1_margin", "top1_margin03"):
            pred = base.copy()
            m = base.isin(pair)
            if rule == "top1_margin":
                m &= (P.max(1) - np.partition(P.to_numpy(), -2, axis=1)[:, -2]) < 0.3
            if rule == "top1_margin03":
                m &= (P.max(1) - np.partition(P.to_numpy(), -2, axis=1)[:, -2]) < 0.15
            pred[m] = np.where(p0[m] >= 0.5, pair[0], pair[1])
            rows.append({"pair": "d" if pair[0].startswith("delta") else "qr" if pair[0] == "rotation" else "pe",
                         "rule": rule, **L.eval_pred(yt, pred, yt.index)})
            print(rows[-1], flush=True)
    # apply all three top1 overrides
    pred = base.copy()
    for pair, (clf, cls) in specs.items():
        p0 = clf.predict_proba(B)[:, list(cls).index(pair[0])]
        m = base.isin(pair)
        pred[m] = np.where(p0[m] >= 0.5, pair[0], pair[1])
    print("all top1", L.eval_pred(yt, pred, yt.index))
    pd.DataFrame(rows).to_csv(OUT / "bench_specialists.csv", index=False)


if __name__ == "__main__":
    main()
