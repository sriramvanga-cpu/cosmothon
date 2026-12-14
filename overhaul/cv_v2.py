"""Star-grouped CV for the candidate final variants."""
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
HGB = {
    "hgb15": dict(max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=2.0, learning_rate=0.05, max_iter=700),
    "hgb31": dict(max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, learning_rate=0.05, max_iter=700),
    "hgb63": dict(max_leaf_nodes=63, min_samples_leaf=40, l2_regularization=3.0, learning_rate=0.05, max_iter=800),
}


def cv(X, y, cfg, seed=0):
    oof = pd.Series(index=y.index, dtype=object)
    for ti, vi in GroupKFold(5).split(X, y, groups=y.index.values):
        m = HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False,
                                           random_state=seed, **cfg)
        m.fit(X.iloc[ti], y.iloc[ti])
        oof.iloc[vi] = m.predict(X.iloc[vi])
    return accuracy_score(y, oof), balanced_accuracy_score(y, oof)


def main():
    df, first, tr, te, cols = L.load()
    Xtr, Xte = L.star_features(df, tr, te, cols)
    y = Xtr.pop("label")
    oof = pd.read_csv(OUT / "oof_quarter.csv", index_col=0)
    Xs = Xtr.join(oof)
    for tag, A in (("star", Xtr), ("star+stack", Xs)):
        for name, cfg in HGB.items():
            a, b = cv(A, y, cfg)
            print(tag, name, f"{a:.4f} {b:.4f}", flush=True)


if __name__ == "__main__":
    main()
