"""How much do the two star-context tolerances matter?

The README admits the context tolerances (~20% for periodogram periods, ~0.2% for
dip periods) were tuned on the same stars they are scored on. This script reruns a
single star-grouped train/test split at three tolerance pairs and writes the held-out
scores, so a reader can see whether the choice is load-bearing.

Run:
  .venv/bin/python experiments/tolerance_sensitivity.py
  .venv/bin/python experiments/tolerance_sensitivity.py --per-class 500
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import train as T  # noqa: E402

ROOT = Path(__file__).parent.parent
OUT = ROOT / "report"


def context(rows, ls_tol, bls_tol):
    # Star-level aggregates (n_quarters, max dip S/N, ...) do not depend on the tolerance;
    # add them with the default call, then overwrite the two repeat columns.
    out = T.add_star_context(rows)
    g = out.groupby("kic", sort=False)
    out["ls_period_repeats"] = g.ls_log_period.transform(lambda s: T.repeats(s.to_numpy(), ls_tol))
    out["bls_period_repeats"] = g.bls_log_period.transform(lambda s: T.repeats(s.to_numpy(), bls_tol))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-class", type=int, default=500, help="stars per class (0 = all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-iter", type=int, default=500)
    args = p.parse_args()

    lab = pd.read_csv(T.DATA / "labels.csv")
    koi = pd.read_csv(T.DATA / "koi.csv")
    labeled = set(lab.kic)
    files = [f for f in sorted(T.FD.LCQ.glob("*.npz"))
             if ".part" not in f.name and int(f.stem.split("_")[0]) in labeled]
    df = lab.merge(T.featurize_all(files), on="kic")
    rank = {q: i for i, q in enumerate(T.FD.ORDER)}
    first = df.assign(r=df.quarter.map(rank)).sort_values(["r", "file"]).drop_duplicates("kic").drop(columns="r")
    stars = first[first.label != "candidate"][["kic", "label"]]
    if args.per_class:
        stars = pd.concat([g.sample(min(len(g), args.per_class), random_state=0) for _, g in stars.groupby("label")])
    keep = set(stars.kic)
    df, first = df[df.kic.isin(keep)], first[first.kic.isin(keep)]
    train_s, test_s = train_test_split(stars, test_size=0.25, stratify=stars.label, random_state=args.seed)
    cols = [c for c in df.columns if c not in ("kic", "label", "file", "quarter")] + T.CONTEXT
    fp = set(koi.query("koi_disposition == 'FALSE POSITIVE' and koi_fpflag_ss == 1 and koi_fpflag_co == 0").kepid)

    rows = []
    for ls_tol, bls_tol in ((0.05, 0.0005), (0.08, 0.001), (0.12, 0.002)):
        d = context(df.drop(columns=T.CONTEXT, errors="ignore"), ls_tol, bls_tol)
        f = context(first.drop(columns=T.CONTEXT, errors="ignore"), ls_tol, bls_tol)
        train, test = d[d.kic.isin(train_s.kic)], d[d.kic.isin(test_s.kic)]
        held = f[f.kic.isin(test_s.kic)].reset_index(drop=True)
        model = T.fit_model(train, cols, seed=args.seed, max_iter=args.max_iter)
        P = T.star_proba(model, test, cols, held.kic)
        held = held.assign(pred=P.idxmax(axis=1).values)
        planet_like = ((held.label == "eclipsing_binary") & held.kic.isin(fp)).values
        rows.append({"ls_tol": ls_tol, "bls_tol": bls_tol, **T.scores(held.label, held.pred, planet_like),
                     "n_test": len(held)})
        print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / "tolerance_sensitivity.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
