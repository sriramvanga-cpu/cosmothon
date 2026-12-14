"""Evaluate a 7-class model that keeps the 131 delta Scuti + gamma Doradus `hybrid` stars.

The original pipeline drops stars present in both catalogs. Here they get their own
class. The original six-class train/test split is preserved exactly (same seed and
ordering as train.py); hybrid stars are split 75/25 separately. The baseline six-class
model is scored on the same original test stars.

Run after experiments/add_hybrid.py:
  .venv/bin/python experiments/hybrid_class.py
  .venv/bin/python experiments/hybrid_class.py --per-class 500
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent))
import train as T  # noqa: E402

ROOT = Path(__file__).parent.parent
OUT = ROOT / "report"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-class", type=int, default=0, help="sample original stars per class (0 = all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--baseline-model", type=Path, default=T.DATA / "model.joblib")
    args = p.parse_args()

    labels = pd.read_csv(T.DATA / "labels_hybrid.csv").drop_duplicates("kic")
    koi = pd.read_csv(T.DATA / "koi.csv")
    labeled = set(labels.kic)
    files = [f for f in sorted(T.FD.LCQ.glob("*.npz"))
             if ".part" not in f.name and int(f.stem.split("_")[0]) in labeled]
    df = T.add_star_context(labels.merge(T.featurize_all(files), on="kic"))
    cols = [c for c in df.columns if c not in ("kic", "label", "file", "quarter")]

    # Match train.py's one-quarter-per-star ordering before splitting, so the original test stars are identical.
    rank = {q: i for i, q in enumerate(T.FD.ORDER)}
    first = df.assign(r=df.quarter.map(rank)).sort_values(["r", "file"]).drop_duplicates("kic").drop(columns="r")
    stars = first[first.label != "candidate"][["kic", "label"]]
    hyb = stars[stars.label == "hybrid"].kic
    orig = stars[stars.label != "hybrid"]
    if args.per_class:
        orig = pd.concat([g.sample(min(len(g), args.per_class), random_state=0) for _, g in orig.groupby("label")])
    train_6, test_6 = train_test_split(orig, test_size=0.25, stratify=orig.label, random_state=args.seed)
    train_h, test_h = train_test_split(hyb, test_size=0.25, random_state=args.seed)
    train_k, test_k = list(train_6.kic) + list(train_h), list(test_6.kic) + list(test_h)
    train, test = df[df.kic.isin(train_k)], df[df.kic.isin(test_k)]

    T.CLASSES.append("hybrid")
    model = T.fit_model(train, cols, seed=args.seed)
    P = T.star_proba(model, test, cols, test_k)
    y = P.index.to_series().map(labels.set_index("kic").label)
    pred = P.idxmax(axis=1)
    fp = set(koi.query("koi_disposition == 'FALSE POSITIVE' and koi_fpflag_ss == 1 and koi_fpflag_co == 0").kepid)
    like6 = (P.index.isin(test_6.kic)) & (P.index.to_series().map(labels.set_index("kic").label) == "eclipsing_binary") & P.index.isin(fp)

    rows = []
    if args.baseline_model.exists():
        base = T.joblib.load(args.baseline_model)
        bcols = list(base.feature_names_in_)
        Pb = T.star_proba(base, df[df.kic.isin(test_6.kic)], bcols, list(test_6.kic))
        rows.append({"model": "baseline_6class", "subset": "original_test", "n": len(Pb),
                     **T.scores(Pb.index.to_series().map(labels.set_index("kic").label), Pb.idxmax(axis=1),
                                ((Pb.index.to_series().map(labels.set_index("kic").label) == "eclipsing_binary")
                                 & Pb.index.isin(fp)).values)})
    orig_mask = P.index.isin(test_6.kic)
    rows.append({"model": "hybrid_7class", "subset": "original_test", "n": int(orig_mask.sum()),
                 **T.scores(y[orig_mask], pred[orig_mask], like6[orig_mask]),
                 "called_hybrid": int((pred[orig_mask] == "hybrid").sum())})
    hyb_mask = P.index.isin(test_h)
    rows.append({"model": "hybrid_7class", "subset": "hybrid_test", "n": int(hyb_mask.sum()),
                 "accuracy": round(float((pred[hyb_mask] == "hybrid").mean()), 4),
                 "called_hybrid": int((pred[hyb_mask] == "hybrid").sum())})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "hybrid_comparison.csv", index=False)
    print(out.to_string(index=False))
    print("\n7-class held-out confusion:")
    print(pd.crosstab(y, pred).to_string())


if __name__ == "__main__":
    main()
