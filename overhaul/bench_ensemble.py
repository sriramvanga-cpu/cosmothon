"""Test soft ensembles of the final star-level variants."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).parent))
import v2lib as L  # noqa: E402

OUT = Path(__file__).parent / "report"
CFG = {
    "hgb15": dict(max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=2.0, learning_rate=0.05, max_iter=700),
    "hgb31": dict(max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, learning_rate=0.05, max_iter=700),
    "hgb63": dict(max_leaf_nodes=63, min_samples_leaf=40, l2_regularization=3.0, learning_rate=0.05, max_iter=800),
}


def fit(X, y, cfg):
    return HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False,
                                          random_state=0, **cfg).fit(X, y)


def proba(m, X, index):
    return pd.DataFrame(m.predict_proba(X), columns=m.classes_, index=index)


def main():
    df, first, tr, te, cols = L.load()
    A, B = L.star_features(df, tr, te, cols)
    y = A.pop("label")
    yte = B.pop("label")
    oof = pd.read_csv(OUT / "oof_quarter.csv", index_col=0)
    tp = pd.read_csv(OUT / "test_quarter_proba.csv", index_col=0)
    As, Bs = A.join(oof), B.join(tp)
    models = {
        "hgb15_star": (fit(A, y, CFG["hgb15"]), A, B),
        "hgb63_star": (fit(A, y, CFG["hgb63"]), A, B),
        "hgb15_stack": (fit(As, y, CFG["hgb15"]), As, Bs),
        "hgb31_stack": (fit(As, y, CFG["hgb31"]), As, Bs),
        "hgb63_stack": (fit(As, y, CFG["hgb63"]), As, Bs),
    }
    P = {}
    rows = []
    for name, (m, Xtr, Xte) in models.items():
        p = proba(m, Xte, yte.index)
        P[name] = p
        rows.append({"model": name, **L.eval_pred(yte, p.idxmax(1), yte.index)})
        print(rows[-1], flush=True)
    pairs = [
        ("hgb15_stack", "hgb63_star"),
        ("hgb31_stack", "hgb63_star"),
        ("hgb15_stack", "hgb31_stack"),
        ("hgb15_stack", "hgb31_stack", "hgb63_star"),
        ("hgb15_stack", "hgb63_star", "hgb15_star"),
        ("hgb31_stack", "hgb63_star", "hgb15_star"),
    ]
    for names in pairs:
        p = sum(P[n] for n in names) / len(names)
        rows.append({"model": "+".join(names), **L.eval_pred(yte, p.idxmax(1), yte.index)})
        print(rows[-1], flush=True)
    out = pd.DataFrame(rows).sort_values(["accuracy", "balanced_accuracy"], ascending=False)
    out.to_csv(OUT / "bench_ensemble.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
