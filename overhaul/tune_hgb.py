"""Star-grouped CV hyperparameter search for the overhaul's star-level HGB."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import v2lib as L  # noqa: E402


def main():
    df, first, tr, te, cols = L.load()
    X, _ = L.star_features(df, tr, te, cols)
    y = X.pop("label")
    groups = y.index.values
    rng = np.random.default_rng(7)
    seen = set()
    configs = []
    while len(configs) < 36:
        cfg = dict(
            max_leaf_nodes=int(rng.choice([7, 15, 31, 63])),
            min_samples_leaf=int(rng.choice([5, 10, 20, 40, 80])),
            l2_regularization=float(rng.choice([0.0, 1.0, 3.0, 10.0])),
            learning_rate=float(rng.choice([0.03, 0.05, 0.08])),
            max_iter=int(rng.choice([300, 500, 800])),
        )
        key = tuple(cfg.values())
        if key not in seen:
            seen.add(key)
            configs.append(cfg)
    rows = []
    t0 = time.time()
    for ci, cfg in enumerate(configs, 1):
        oof = pd.Series(index=y.index, dtype=object)
        for ti, vi in GroupKFold(5).split(X, y, groups):
            m = HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False,
                                               random_state=0, **cfg)
            m.fit(X.iloc[ti], y.iloc[ti])
            oof.iloc[vi] = m.predict(X.iloc[vi])
        acc = accuracy_score(y, oof)
        bal = balanced_accuracy_score(y, oof)
        rows.append({**cfg, "accuracy": acc, "balanced": bal})
        print(ci, cfg, f"{acc:.4f} {bal:.4f}", f"{time.time()-t0:.0f}s", flush=True)
    out = pd.DataFrame(rows).sort_values(["balanced", "accuracy"], ascending=False)
    out.to_csv("overhaul/report/tune_hgb.csv", index=False)
    print(out.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
