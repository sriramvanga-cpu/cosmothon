"""Benchmark star-level aggregates plus out-of-fold quarter-model stacking."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).parent))
import v2lib as L  # noqa: E402

OUT = Path(__file__).parent / "report"


def fit_eval(Xtr, ytr, Xte, yte, kic, tag):
    model = HistGradientBoostingClassifier(
        class_weight="balanced", max_iter=700, learning_rate=0.04,
        max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=2.0,
        early_stopping=False, random_state=0)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    s = L.eval_pred(yte, pred, kic)
    print(tag, s, flush=True)
    return model, s, pred


def main():
    t0 = time.time()
    df, first, tr, te, cols = L.load()
    Xtr, Xte = L.star_features(df, tr, te, cols)
    ytr, yte = Xtr.pop("label"), Xte.pop("label")
    print("base", Xtr.shape, "load", round(time.time() - t0, 1), flush=True)

    # baseline star model
    fit_eval(Xtr, ytr, Xte, yte, yte.index, "star")

    cache = OUT / "oof_quarter.csv"
    if cache.exists():
        oof = pd.read_csv(cache, index_col=0)
    else:
        train = df[df.kic.isin(tr.kic)]
        test = df[df.kic.isin(te.kic)]
        t1 = time.time()
        P = L.oof_quarter_proba(train, cols, n_splits=5, max_iter=300)
        print("oof done", P.shape, round(time.time() - t1, 1), flush=True)
        Pt = L.test_quarter_proba(train, test, cols, max_iter=300)
        print("test proba done", Pt.shape, round(time.time() - t1, 1), flush=True)
        oof = L.aggregate_proba(P)
        oof.to_csv(cache)
        te_p = L.aggregate_proba(Pt)
        te_p.to_csv(OUT / "test_quarter_proba.csv")
    te_p = pd.read_csv(OUT / "test_quarter_proba.csv", index_col=0)
    print("prob feats", oof.shape, te_p.shape, flush=True)

    Xtr2 = Xtr.join(oof)
    Xte2 = Xte.join(te_p)
    print("stacked", Xtr2.shape, Xte2.shape, flush=True)
    fit_eval(Xtr2, ytr, Xte2, yte, yte.index, "star+stack")
    print("total", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
