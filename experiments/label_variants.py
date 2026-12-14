"""Does the Santos+ consensus quiet/rotation label variant help, and on whose labels?

Trains on the original and consensus label sets with the SAME star split, then scores
each model against both label sets. This separates "the model got better" from "the
test labels moved".

Run:
  .venv/bin/python experiments/label_variants.py --per-class 500
  .venv/bin/python experiments/label_variants.py            # all stars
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
    p.add_argument("--per-class", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    labels = pd.read_csv(T.DATA / "labels.csv").drop_duplicates("kic")
    cons = pd.read_csv(T.DATA / "labels_consensus.csv").drop_duplicates("kic")
    koi = pd.read_csv(T.DATA / "koi.csv")
    maps = {"original": labels.set_index("kic").label, "consensus": cons.set_index("kic").label}

    labeled = set(labels.kic)
    files = [f for f in sorted(T.FD.LCQ.glob("*.npz"))
             if ".part" not in f.name and int(f.stem.split("_")[0]) in labeled]
    df = T.add_star_context(labels.merge(T.featurize_all(files), on="kic"))
    cols = [c for c in df.columns if c not in ("kic", "label", "file", "quarter")]
    stars = df[df.label != "candidate"].drop_duplicates("kic")[["kic", "label"]]
    if args.per_class:
        stars = pd.concat([g.sample(min(len(g), args.per_class), random_state=0) for _, g in stars.groupby("label")])
    train_s, test_s = train_test_split(stars, test_size=0.25, stratify=stars.label, random_state=args.seed)
    fp = set(koi.query("koi_disposition == 'FALSE POSITIVE' and koi_fpflag_ss == 1 and koi_fpflag_co == 0").kepid)

    rows = []
    for train_name in ("original", "consensus"):
        rows_train = df[df.kic.isin(train_s.kic)].assign(label=lambda d: d.kic.map(maps[train_name]))
        rows_train = rows_train[rows_train.label.notna()]
        model = T.fit_model(rows_train, cols, seed=args.seed)
        rows_test = df[df.kic.isin(test_s.kic)]
        P = T.star_proba(model, rows_test, cols, test_s.kic)
        for eval_name in ("original", "consensus"):
            y = P.index.to_series().map(maps[eval_name])
            like = (P.index.to_series().map(maps["original"]) == "eclipsing_binary") & P.index.isin(fp)
            rows.append({"trained_on": train_name, "scored_on": eval_name, "n_test": len(y),
                         **T.scores(y, P.idxmax(axis=1), like.values)})
            print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / "label_variant_comparison.csv", index=False)
    print("\n" + out.to_string(index=False))


if __name__ == "__main__":
    main()
