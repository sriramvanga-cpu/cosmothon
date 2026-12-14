"""Train, evaluate, and package the overhauled Kepler classifier.

Architecture:
  * one row per star, built from all of its quarter features (mean/std/min/max,
    clearest-quarter and strongest-variability-quarter snapshots, detection counts,
    and a few explicit ratios);
  * out-of-fold quarter-model probabilities as stacked star-level features;
  * a soft ensemble of two stacked HGBs and one plain star-level HGB.

Run:
  .venv/bin/python overhaul/train_v2.py
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))
import v2lib as L  # noqa: E402
import train as T  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "report"
MODEL = HERE / "model.joblib"
ORDER = ["planet", "eclipsing_binary", "delta_scuti", "gamma_dor", "rotation", "quiet"]
CFG15 = dict(max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=2.0, learning_rate=0.05, max_iter=700)
CFG31 = dict(max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, learning_rate=0.05, max_iter=700)
CFG63 = dict(max_leaf_nodes=63, min_samples_leaf=40, l2_regularization=3.0, learning_rate=0.05, max_iter=800)


def hgb(cfg, seed=0):
    return HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False,
                                          random_state=seed, **cfg)


def fit(X, y, cfg, seed=0):
    return hgb(cfg, seed).fit(X, y)


def proba(model, X, index):
    return pd.DataFrame(model.predict_proba(X), columns=model.classes_, index=index).reindex(columns=ORDER)


def ensure_stack(df, tr, te, cols):
    oof_path = OUT / "oof_quarter.csv"
    test_path = OUT / "test_quarter_proba.csv"
    train = df[df.kic.isin(tr.kic)]
    test = df[df.kic.isin(te.kic)]
    if oof_path.exists() and test_path.exists():
        return pd.read_csv(oof_path, index_col=0), pd.read_csv(test_path, index_col=0)
    t = time.time()
    P = L.oof_quarter_proba(train, cols, n_splits=5, max_iter=300)
    Pt = L.test_quarter_proba(train, test, cols, max_iter=300)
    oof, tp = L.aggregate_proba(P), L.aggregate_proba(Pt)
    oof.to_csv(oof_path)
    tp.to_csv(test_path)
    print(f"stack cache rebuilt in {time.time()-t:.0f}s", flush=True)
    return oof, tp


def bootstrap_delta(y, old_pred, new_pred, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    old_ok = (np.asarray(old_pred) == y).astype(float)
    new_ok = (np.asarray(new_pred) == y).astype(float)
    idx = np.arange(len(y))
    da, db = [], []
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        da.append(new_ok[s].mean() - old_ok[s].mean())
        # balanced accuracy needs class-wise means
        def bal(ok):
            return np.mean([ok[y[s] == c].mean() for c in ORDER if (y[s] == c).any()])
        db.append(bal(new_ok[s]) - bal(old_ok[s]))
    return {"acc_delta": [round(float(np.percentile(da, 2.5)), 4), round(float(np.percentile(da, 97.5)), 4)],
            "bal_delta": [round(float(np.percentile(db, 2.5)), 4), round(float(np.percentile(db, 97.5)), 4)],
            "acc_delta_mean": round(float(np.mean(da)), 4), "bal_delta_mean": round(float(np.mean(db)), 4)}


def cv_ensemble(y):
    paths = [OUT / "oof_hgb15_proba.csv", OUT / "oof_hgb31_proba.csv", OUT / "oof_hgb63_star_proba.csv"]
    if not all(p.exists() for p in paths):
        return None
    P = sum(pd.read_csv(p, index_col=0).reindex(index=y.index, columns=ORDER) for p in paths) / len(paths)
    pred = P.idxmax(axis=1)
    fold = pd.Series(index=y.index, dtype=int)
    for i, (_, vi) in enumerate(GroupKFold(5).split(P, y, groups=y.index.values)):
        fold.iloc[vi] = i
    acc = (pred == y).groupby(fold).mean()
    bal = []
    for f in sorted(fold.unique()):
        m = fold == f
        bal.append(np.mean([(pred[m] == y[m])[y[m] == c].mean() for c in ORDER if (y[m] == c).any()]))
    return {"accuracy": round(float((pred == y).mean()), 4), "balanced_accuracy": round(float(np.mean(bal)), 4),
            "fold_accuracy": [round(float(v), 4) for v in acc.values],
            "fold_balanced": [round(float(v), 4) for v in bal],
            "accuracy_std": round(float(acc.std()), 4), "balanced_std": round(float(np.std(bal)), 4)}


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    df, first, tr, te, cols = L.load()
    A, B = L.star_features(df, tr, te, cols)
    y, yt = A.pop("label"), B.pop("label")
    oof, tp = ensure_stack(df, tr, te, cols)
    As, Bs = A.join(oof), B.join(tp)
    print("train", A.shape, As.shape, "test", B.shape, Bs.shape, flush=True)

    # final stacked models and one unstacked hedge
    m15 = fit(As, y, CFG15)
    m31 = fit(As, y, CFG31)
    m63 = fit(A, y, CFG63)

    held = first[first.kic.isin(te.kic)].reset_index(drop=True).set_index("kic")
    P15 = proba(m15, Bs, B.index).reindex(held.index)
    P31 = proba(m31, Bs, B.index).reindex(held.index)
    P63 = proba(m63, B, B.index).reindex(held.index)
    P = (P15 + P31 + P63) / 3
    pred = P.idxmax(axis=1).reindex(held.index)
    ytrue = held.label

    koi = pd.read_csv(ROOT / "data" / "koi.csv")
    fp = set(koi.query("koi_disposition == 'FALSE POSITIVE' and koi_fpflag_ss == 1 and koi_fpflag_co == 0").kepid)
    like = ((ytrue == "eclipsing_binary") & held.index.isin(fp))
    scores = T.scores(ytrue.values, pred.values, like.values)
    cm = confusion_matrix(ytrue, pred, labels=ORDER)

    # old version on the identical split
    old_model = joblib.load(ROOT / "data" / "model.joblib")
    test_rows = df[df.kic.isin(te.kic)]
    oldP = T.star_proba(old_model, test_rows, list(old_model.feature_names_in_), held.index)
    old_pred = oldP.idxmax(axis=1).reindex(held.index)
    old_scores = T.scores(ytrue.values, old_pred.values, like.values)
    old_ok = (old_pred == ytrue).to_numpy()
    new_ok = (pred == ytrue).to_numpy()
    b = int((old_ok & ~new_ok).sum())
    c = int((~old_ok & new_ok).sum())
    mcnemar_p = float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
    delta = bootstrap_delta(ytrue.values, old_pred.values, pred.values)

    # calibration / confidence / ambiguity / quiet-rotation
    cal = T.calibration(ytrue.values, P)
    conf = T.confidence_table(ytrue.values, P)
    amb = T.ambiguity(ytrue.values, P)
    qr = T.quiet_rotation_scores(held.assign(pred=pred.values).reset_index())

    # planet periods recovered
    best = df.sort_values("bls_snr").drop_duplicates("kic", keep="last").set_index("kic")
    planets = best.loc[held.index[held.label == "planet"]].reset_index()
    planets["recovered"] = [T.period_recovered(10 ** r.bls_log_period, r.kic, koi) for r in planets.itertuples()]

    # error pairs
    err = held.assign(pred=pred.values, conf=P.max(axis=1).values)
    err = err[err.label != err.pred]
    pairs = err.groupby(["label", "pred"]).size().sort_values(ascending=False)
    err.to_csv(OUT / "errors_v2.csv")

    # feature importance on held-out stars for the strongest single model
    imp = permutation_importance(m31, Bs, yt, scoring="balanced_accuracy", n_repeats=2,
                                 random_state=0, n_jobs=8)
    fi = pd.DataFrame({"feature": Bs.columns, "drop": imp.importances_mean,
                       "std": imp.importances_std}).sort_values("drop", ascending=False)
    fi.to_csv(OUT / "importance_v2.csv", index=False)

    cv = cv_ensemble(y)

    # candidate stars
    cand = first[first.label == "candidate"][["kic"]].reset_index(drop=True)
    crows = df[df.kic.isin(cand.kic)]
    Ac = L._agg(crows, cols)
    qmodel = T.make_model(max_iter=300).fit(
        T._blank_context(df[df.kic.isin(tr.kic)], cols,
                         np.random.default_rng(0).random(len(df[df.kic.isin(tr.kic)])) < 0.4),
        df[df.kic.isin(tr.kic)].label)
    qP = pd.DataFrame(qmodel.predict_proba(crows[cols]), columns=qmodel.classes_, index=crows.kic.values)
    Asc = Ac.join(L.aggregate_proba(qP))
    Pc15 = proba(m15, Asc[Bs.columns].fillna(0.0), Asc.index)
    Pc31 = proba(m31, Asc[Bs.columns].fillna(0.0), Asc.index)
    Pc63 = proba(m63, Ac[A.columns].fillna(0.0), Asc.index)
    Pc = (Pc15 + Pc31 + Pc63) / 3
    Pc = Pc.reindex(cand.kic)
    top2 = np.sort(Pc.to_numpy(), axis=1)[:, -2:]
    cdf = pd.DataFrame({"kic": cand.kic.values, "pred": Pc.idxmax(axis=1).values,
                        "p_planet": Pc["planet"].values,
                        "margin": (top2[:, 1] - top2[:, 0]).round(3),
                        "confidence": Pc.max(axis=1).values.round(3)})
    cdf["uncertain"] = (cdf.confidence < 0.6) | (cdf.margin < 0.2)
    kc = koi.drop_duplicates("kepid").set_index("kepid")
    cdf["koi"] = cdf.kic.map(kc.kepoi_name)
    cdf["catalog_period"] = cdf.kic.map(kc.koi_period)
    cdf["bls_period"] = [10 ** Ac.loc[k, "best_bls_log_period"] for k in cdf.kic]
    cdf["period_match"] = [T.period_recovered(p, k, koi) for k, p in zip(cdf.kic, cdf.bls_period)]
    cdf = cdf[["kic", "koi", "pred", "p_planet", "confidence", "margin", "uncertain",
               "catalog_period", "bls_period", "period_match"]]
    cdf.to_csv(OUT / "candidates_v2.csv", index=False)
    if (ROOT / "report" / "candidates.csv").exists():
        oldc = pd.read_csv(ROOT / "report" / "candidates.csv")[["kic", "pred"]].rename(columns={"pred": "v1_pred"})
        cdf.merge(oldc, on="kic", how="left").to_csv(OUT / "candidates_compare.csv", index=False)

    metrics = {
        "version": "2.0",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "n_train_quarters": int(len(df[df.kic.isin(tr.kic)])),
        "n_test_quarters": int(len(df[df.kic.isin(te.kic)])),
        "n_features": int(Bs.shape[1]), "n_base_features": int(A.shape[1]),
        "n_stack_features": int(oof.shape[1]),
        "test_accuracy": scores["accuracy"], "test_balanced_accuracy": scores["balanced_accuracy"],
        "test_scores": scores,
        "test_ci95": T.bootstrap_metrics(ytrue.values, pred.values),
        "per_class": {k: {m: round(v[m], 3) for m in ("precision", "recall", "f1-score")}
                      for k, v in classification_report(ytrue.values, pred.values, labels=ORDER,
                                                        output_dict=True).items() if k in ORDER},
        "confusion": {"labels": ORDER, "matrix": cm.tolist()},
        "errors": int((pred.values != ytrue.values).sum()),
        "error_pairs": {f"{a}->{b}": int(v) for (a, b), v in pairs.items()},
        "confidence": conf, "calibration": cal, "ambiguity": amb, "quiet_rotation": qr,
        "planet_period_recovered": round(float(planets.recovered.mean()), 4) if len(planets) else None,
        "cv5": cv,
        "comparison_v1": {
            "accuracy": old_scores["accuracy"], "balanced_accuracy": old_scores["balanced_accuracy"],
            "planet_binary_swaps": old_scores["planet_binary_swaps"],
            "accuracy_delta": round(scores["accuracy"] - old_scores["accuracy"], 4),
            "balanced_delta": round(scores["balanced_accuracy"] - old_scores["balanced_accuracy"], 4),
            "mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": mcnemar_p,
            "paired_bootstrap": delta,
        },
        "candidates": {"n": int(len(cdf)), "uncertain": int(cdf.uncertain.sum()),
                       "calls": {k: int(v) for k, v in cdf.pred.value_counts().items()}},
        "environment": {**T.environment_info(), "catboost": None},
        "model": {"type": "soft ensemble: HGB(15 leaves, stacked) + HGB(31, stacked) + HGB(63, plain)",
                  "configs": {"hgb15": CFG15, "hgb31": CFG31, "hgb63": CFG63},
                  "feature_importance_top": fi.head(20).to_dict("records")},
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    fi.to_csv(OUT / "importance_v2.csv", index=False)

    bundle = {
        "version": "2.0", "quarter_model": qmodel, "models": {"hgb15": m15, "hgb31": m31, "hgb63": m63},
        "quarter_cols": cols, "base_star_cols": list(A.columns), "star_cols": list(Bs.columns),
        "stack_cols": list(oof.columns), "classes": ORDER, "metrics": metrics,
    }
    joblib.dump(bundle, MODEL, compress=3)
    print(json.dumps({k: metrics[k] for k in ("test_accuracy", "test_balanced_accuracy", "test_scores",
                                              "comparison_v1", "cv5", "candidates")}, indent=2))
    print("wrote", MODEL, MODEL.stat().st_size // 1_000_000, "MB", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
