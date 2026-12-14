"""Two-stage planet vs eclipsing-binary specialist.

Stage 1 is the six-class model. For every held-out star whose top class is planet or
eclipsing binary, stage 2 asks a binary specialist (trained only on planet/EB quarters)
whether to flip the call. Uses the same star split as train.py (seed 42).

Run after train.py has written data/model.joblib:
  .venv/bin/python experiments/two_stage.py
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
PAIR = ("planet", "eclipsing_binary")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=T.DATA / "model.joblib")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    labels = pd.read_csv(T.DATA / "labels.csv").drop_duplicates("kic")
    koi = pd.read_csv(T.DATA / "koi.csv")
    labeled = set(labels.kic)
    files = [f for f in sorted(T.FD.LCQ.glob("*.npz"))
             if ".part" not in f.name and int(f.stem.split("_")[0]) in labeled]
    df = T.add_star_context(labels.merge(T.featurize_all(files), on="kic"))
    cols = [c for c in df.columns if c not in ("kic", "label", "file", "quarter")]
    rank = {q: i for i, q in enumerate(T.FD.ORDER)}
    first = df.assign(r=df.quarter.map(rank)).sort_values(["r", "file"]).drop_duplicates("kic").drop(columns="r")
    stars = first[first.label != "candidate"][["kic", "label"]]
    train_s, test_s = train_test_split(stars, test_size=0.25, stratify=stars.label, random_state=args.seed)
    train = df[df.kic.isin(train_s.kic)]
    test = df[df.kic.isin(test_s.kic)]
    held = first[first.kic.isin(test_s.kic)].reset_index(drop=True)

    model = T.joblib.load(args.model)
    cols = list(model.feature_names_in_)
    P = T.star_proba(model, test, cols, held.kic)
    base = P.idxmax(axis=1)
    fp = set(koi.query("koi_disposition == 'FALSE POSITIVE' and koi_fpflag_ss == 1 and koi_fpflag_co == 0").kepid)
    like = ((held.label == "eclipsing_binary") & held.kic.isin(fp)).values

    pair_train = train[train.label.isin(PAIR)]
    specialist = T.make_model(max_iter=300).fit(pair_train[cols], pair_train.label)
    Ps = T.star_proba(specialist, test, cols, held.kic)
    flip = Ps["eclipsing_binary"] >= 0.5
    two = base.where(~(base.isin(PAIR)), flip.map({True: "eclipsing_binary", False: "planet"}))
    rows = [
        {"stage": "six_class", **T.scores(held.label, base, like)},
        {"stage": "six_class+specialist", **T.scores(held.label, two, like)},
    ]
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "two_stage_comparison.csv", index=False)
    print(out.to_string(index=False))
    # Both series share the KIC index; held has a RangeIndex, so compare with .to_numpy() there.
    both = held.label.isin(PAIR).to_numpy() & base.isin(PAIR).to_numpy()
    print(f"\nbaseline pair calls: {int(both.sum())}, specialist flips: {int((both & (two.to_numpy() != base.to_numpy())).sum())}")


if __name__ == "__main__":
    main()
