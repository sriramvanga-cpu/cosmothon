"""Evaluate the overhaul's star-level variants on the fixed held-out split."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).parent))
import v2lib as L  # noqa: E402

OUT = Path(__file__).parent / "report"
JOINT = Path(__file__).parent / "joint_features.csv"
HGBS = {
    "hgb15": dict(max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=2.0, learning_rate=0.05, max_iter=700),
    "hgb7": dict(max_leaf_nodes=7, min_samples_leaf=5, l2_regularization=0.0, learning_rate=0.08, max_iter=800),
    "hgb63": dict(max_leaf_nodes=63, min_samples_leaf=40, l2_regularization=3.0, learning_rate=0.05, max_iter=800),
    "hgb31": dict(max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, learning_rate=0.05, max_iter=700),
}


def hgb(cfg):
    return HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False, random_state=0, **cfg)


def run(Xtr, Xte, ytr, yte, tag):
    rows = []
    probs = {}
    for name, cfg in HGBS.items():
        t = time.time()
        m = hgb(cfg).fit(Xtr, ytr)
        P = pd.DataFrame(m.predict_proba(Xte), columns=m.classes_, index=yte.index)
        s = L.eval_pred(yte, P.idxmax(1), yte.index)
        rows.append({"features": tag, "model": name, **s})
        probs[name] = P
        print(rows[-1], f"{time.time()-t:.0f}s", flush=True)
    # CatBoost with the same star features
    t = time.time()
    m = CatBoostClassifier(loss_function="MultiClass", iterations=1200, learning_rate=0.04, depth=6,
                           l2_leaf_reg=3, auto_class_weights="Balanced", random_seed=0,
                           thread_count=8, verbose=False, allow_writing_files=False).fit(Xtr, ytr)
    Pc = pd.DataFrame(m.predict_proba(Xte), columns=m.classes_, index=yte.index)
    s = L.eval_pred(yte, Pc.idxmax(1), yte.index)
    rows.append({"features": tag, "model": "cat6", **s})
    probs["cat6"] = Pc
    print(rows[-1], f"{time.time()-t:.0f}s", flush=True)
    # soft average of the best HGB and CatBoost
    for base in ("hgb15", "hgb7", "hgb63"):
        P = (probs[base] + Pc) / 2
        s = L.eval_pred(yte, P.idxmax(1), yte.index)
        rows.append({"features": tag, "model": f"{base}+cat6", **s})
        probs[f"{base}+cat6"] = P
        print(rows[-1], flush=True)
    return pd.DataFrame(rows), probs


def main():
    df, first, tr, te, cols = L.load()
    Xtr, Xte = L.star_features(df, tr, te, cols)
    ytr, yte = Xtr.pop("label"), Xte.pop("label")
    print("base", Xtr.shape, Xte.shape, flush=True)
    all_rows = []
    for tag, use_joint, use_stack in (("star", False, False), ("star+joint", True, False),
                                      ("star+stack", False, True), ("star+joint+stack", True, True)):
        A, B = Xtr.copy(), Xte.copy()
        if use_joint:
            if not JOINT.exists():
                print("missing", JOINT, flush=True)
                continue
            j = pd.read_csv(JOINT, index_col=0)
            A, B = A.join(j), B.join(j)
        if use_stack:
            oof = pd.read_csv(OUT / "oof_quarter.csv", index_col=0)
            tp = pd.read_csv(OUT / "test_quarter_proba.csv", index_col=0)
            A, B = A.join(oof), B.join(tp)
        rows, _ = run(A, B, ytr, yte, tag)
        all_rows.append(rows)
    out = pd.concat(all_rows, ignore_index=True).sort_values(["accuracy", "balanced_accuracy"], ascending=False)
    out.to_csv(OUT / "bench_v2.csv", index=False)
    print("\n" + out.to_string(index=False))


if __name__ == "__main__":
    main()
