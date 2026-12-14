"""Do the star-level dip/variability aggregates earn their place?

Compares the two original period-repeat features with the extended add_star_context
(n_quarters, max dip S/N, number of quarters with S/N > 5, max depth, max periodogram
power, max odd/even and secondary statistics, median ingress fraction) on one
star-grouped split.

Run:
  .venv/bin/python experiments/context_features.py --per-class 500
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
OLD = ["ls_period_repeats", "bls_period_repeats"]


def context_old(rows):
    g = rows.groupby("kic", sort=False)
    return rows.assign(ls_period_repeats=g.ls_log_period.transform(lambda s: T.repeats(s.to_numpy(), 0.08)),
                       bls_period_repeats=g.bls_log_period.transform(lambda s: T.repeats(s.to_numpy(), 0.001)))


def context_extended(rows):
    g = rows.groupby("kic", sort=False)
    out = rows.assign(
        ls_period_repeats=g.ls_log_period.transform(lambda s: T.repeats(s.to_numpy(), 0.08)),
        bls_period_repeats=g.bls_log_period.transform(lambda s: T.repeats(s.to_numpy(), 0.001)),
        n_quarters=g.kic.transform("size"),
        bls_snr_max=g.bls_snr.transform("max"),
        bls_snr_mean=g.bls_snr.transform("mean"),
        n_bls_snr_gt5=g.bls_snr.transform(lambda s: int((s > 5).sum())),
        bls_depth_max=g.bls_log_depth.transform("max"),
        ls_power_max=g.ls_power.transform("max"),
        max_odd_even=g.odd_even.transform("max"),
        max_secondary=g.secondary.transform("max"),
        ingress_frac_median=g.ingress_frac.transform("median"))
    return out.assign(**{c: out[c].where(out.n_quarters >= 2) for c in T.CONTEXT + [
        "n_quarters", "bls_snr_max", "bls_snr_mean", "n_bls_snr_gt5", "bls_depth_max", "ls_power_max",
        "max_odd_even", "max_secondary", "ingress_frac_median"]})


def evaluate(df, first, train_s, test_s, cols, koi):
    train, test = df[df.kic.isin(train_s.kic)], df[df.kic.isin(test_s.kic)]
    held = first[first.kic.isin(test_s.kic)].reset_index(drop=True)
    model = T.fit_model(train, cols, seed=42)
    P = T.star_proba(model, test, cols, held.kic)
    held = held.assign(pred=P.idxmax(axis=1).values)
    fp = set(koi.query("koi_disposition == 'FALSE POSITIVE' and koi_fpflag_ss == 1 and koi_fpflag_co == 0").kepid)
    like = ((held.label == "eclipsing_binary") & held.kic.isin(fp)).values
    return T.scores(held.label, held.pred, like), len(held)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-class", type=int, default=500)
    args = p.parse_args()

    labels = pd.read_csv(T.DATA / "labels.csv").drop_duplicates("kic")
    koi = pd.read_csv(T.DATA / "koi.csv")
    labeled = set(labels.kic)
    files = [f for f in sorted(T.FD.LCQ.glob("*.npz"))
             if ".part" not in f.name and int(f.stem.split("_")[0]) in labeled]
    base = labels.merge(T.featurize_all(files), on="kic")
    rank = {q: i for i, q in enumerate(T.FD.ORDER)}
    first0 = base.assign(r=base.quarter.map(rank)).sort_values(["r", "file"]).drop_duplicates("kic").drop(columns="r")
    stars = first0[first0.label != "candidate"][["kic", "label"]]
    if args.per_class:
        stars = pd.concat([g.sample(min(len(g), args.per_class), random_state=0) for _, g in stars.groupby("label")])
    train_s, test_s = train_test_split(stars, test_size=0.25, stratify=stars.label, random_state=42)
    keep = set(stars.kic)
    base, first0 = base[base.kic.isin(keep)], first0[first0.kic.isin(keep)]

    rows = []
    for name, fn in (("old_repeats_only", context_old), ("extended_context", context_extended)):
        df = fn(base)
        first = fn(first0)
        cols = [c for c in df.columns if c not in ("kic", "label", "file", "quarter")]
        score, n = evaluate(df, first, train_s, test_s, cols, koi)
        rows.append({"features": name, "n_features": len(cols), "n_test": n, **score})
        print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "context_feature_comparison.csv", index=False)
    print("\n" + out.to_string(index=False))


if __name__ == "__main__":
    main()
