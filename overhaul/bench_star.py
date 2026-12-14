"""Quick star-level benchmark for the overhaul. Read-only against the current cache."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import train as T  # noqa: E402

CACHE = ROOT / "data" / "features_q_863b6950.csv"
LABELS = ROOT / "data" / "labels.csv"
KOI = ROOT / "data" / "koi.csv"
DROP = {"kic", "label", "file", "quarter"}


def build():
    lab = pd.read_csv(LABELS)
    df = T.add_star_context(lab.merge(pd.read_csv(CACHE), on="kic"))
    cols = [c for c in df.columns if c not in DROP]
    first = (df.assign(r=df.quarter.map({q: i for i, q in enumerate(T.FD.ORDER)}))
               .sort_values(["r", "file"]).drop_duplicates("kic").drop(columns="r"))
    first = T.add_star_context(first)
    stars = first[first.label != "candidate"][["kic", "label"]]
    tr, te = train_test_split(stars, test_size=0.25, stratify=stars.label, random_state=42)
    train, test = df[df.kic.isin(tr.kic)], df[df.kic.isin(te.kic)]

    def aggregates(rows, context):
        g = rows.groupby("kic", sort=False)
        a = g[cols].agg(["mean", "std", "median", "min", "max"])
        a.columns = [f"{x}_{y}" for x, y in a.columns]
        a["n_quarters"] = g.size()
        # clearest dip and strongest variability quarter
        b = rows.loc[g.bls_snr.idxmax(), ["kic"] + cols].set_index("kic").add_prefix("best_")
        l = rows.loc[g.ls_power.idxmax(), ["kic"] + cols].set_index("kic").add_prefix("lsbest_")
        out = a.join(b).join(l)
        # simple detection counts
        for t in (3, 5, 10, 20):
            out[f"n_bls_snr_gt{t}"] = g.bls_snr.apply(lambda s: (s > t).sum())
        out["n_bls_depth_gt1pct"] = g.bls_log_depth.apply(lambda s: (10 ** s > 0.01).sum())
        out["n_odd_even_gt3"] = g.odd_even.apply(lambda s: (s > 3).sum())
        out["n_secondary_gt3"] = g.secondary.apply(lambda s: (s > 3).sum())
        out["n_ingress_gt_0p3"] = g.ingress_frac.apply(lambda s: (s > 0.3).sum())
        out["mean_abs_bls_period_jump"] = g.bls_log_period.apply(lambda s: np.abs(np.diff(s)).mean() if len(s) > 1 else np.nan)
        out["mean_abs_ls_period_jump"] = g.ls_log_period.apply(lambda s: np.abs(np.diff(s)).mean() if len(s) > 1 else np.nan)
        return out.join(context.set_index("kic")[["label"]])

    Xtr = aggregates(train, tr)
    Xte = aggregates(test, te)
    return Xtr, Xte, stars, tr, te, first


def main():
    Xtr, Xte, stars, tr, te, first = build()
    ytr, yte = Xtr.pop("label"), Xte.pop("label")
    print("features", Xtr.shape, "train", len(ytr), "test", len(yte))
    print(ytr.value_counts().to_dict())
    koi = pd.read_csv(KOI)
    fp = set(koi.query("koi_disposition == 'FALSE POSITIVE' and koi_fpflag_ss == 1 and koi_fpflag_co == 0").kepid)
    like = ((yte == "eclipsing_binary") & yte.index.isin(fp)).values

    models = {
        "hgb": HistGradientBoostingClassifier(
            class_weight="balanced", max_iter=500, learning_rate=0.05,
            max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0,
            early_stopping=False, random_state=0),
        "hgb_shallow": HistGradientBoostingClassifier(
            class_weight="balanced", max_iter=500, learning_rate=0.05,
            max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=2.0,
            early_stopping=False, random_state=0),
        "extra": ExtraTreesClassifier(
            n_estimators=1000, max_features=0.3, min_samples_leaf=1,
            class_weight="balanced", n_jobs=8, random_state=0),
        "extra_leaf2": ExtraTreesClassifier(
            n_estimators=1000, max_features=0.3, min_samples_leaf=2,
            class_weight="balanced", n_jobs=8, random_state=0),
        "rf": RandomForestClassifier(
            n_estimators=1000, max_features=0.3, min_samples_leaf=1,
            class_weight="balanced_subsample", n_jobs=8, random_state=0),
    }
    rows = []
    for name, model in models.items():
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        s = T.scores(yte.values, pred, like)
        rows.append({"model": name, **s})
        print(name, rows[-1], flush=True)
        # save probabilities for later stacking
        np.savez(f"overhaul/report/bench_{name}.npz", proba=model.predict_proba(Xte), classes=model.classes_,
                 y=yte.values, kic=yte.index.values)
    out = pd.DataFrame(rows)
    out.to_csv("overhaul/report/bench_star.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
