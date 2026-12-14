"""Tune per-class probability multipliers on star-grouped OOF predictions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import v2lib as L  # noqa: E402

OUT = Path(__file__).parent / "report"
CFG = dict(max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, learning_rate=0.05, max_iter=700)


def oof_proba(X, y):
    P = pd.DataFrame(np.nan, index=y.index, columns=sorted(y.unique()))
    for ti, vi in GroupKFold(5).split(X, y, groups=y.index.values):
        m = HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False,
                                           random_state=0, **CFG).fit(X.iloc[ti], y.iloc[ti])
        P.loc[y.index[vi], m.classes_] = m.predict_proba(X.iloc[vi])
    return P


def tune(P, y, metric):
    cls = list(P.columns)
    w = np.ones(len(cls))
    best = metric(y, np.asarray(P.columns)[P.to_numpy().argmax(1)])
    grid = np.linspace(0.45, 2.2, 36)
    for _ in range(3):
        changed = False
        for i in range(len(cls)):
            old = w[i]
            scores = []
            for v in grid:
                w[i] = v
                pred = np.asarray(cls)[np.argmax(P.to_numpy() * w, axis=1)]
                scores.append(metric(y, pred))
            j = int(np.argmax(scores))
            if scores[j] > best + 1e-9:
                best = scores[j]
                w[i] = grid[j]
                changed = True
            else:
                w[i] = old
        if not changed:
            break
    return w, best


def main():
    df, first, tr, te, cols = L.load()
    A, B = L.star_features(df, tr, te, cols)
    y = A.pop("label")
    yt = B.pop("label")
    oof = pd.read_csv(OUT / "oof_quarter.csv", index_col=0)
    tp = pd.read_csv(OUT / "test_quarter_proba.csv", index_col=0)
    A, B = A.join(oof), B.join(tp)
    P = oof_proba(A, y)
    P.to_csv(OUT / "oof_hgb31_proba.csv")
    for name, metric in (("balanced", balanced_accuracy_score), ("accuracy", accuracy_score)):
        w, best = tune(P, y, metric)
        print(name, "weights", dict(zip(P.columns, np.round(w, 3))), "oof", round(best, 4), flush=True)
        pred = np.asarray(P.columns)[np.argmax(P.to_numpy() * w, axis=1)]
        print(" oof acc/bal", accuracy_score(y, pred), balanced_accuracy_score(y, pred), flush=True)
        # apply to the held-out test probabilities from the full-data model
        Pt = pd.read_csv(OUT / "proba_hgb31_stack.csv", index_col=0)[P.columns]
        predt = np.asarray(P.columns)[np.argmax(Pt.to_numpy() * w, axis=1)]
        print(" test", L.eval_pred(yt, predt, yt.index), flush=True)


if __name__ == "__main__":
    main()
