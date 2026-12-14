"""Shared feature builders for the overhaul."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, train_test_split

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import train as T  # noqa: E402

CACHE = ROOT / "data" / "features_q_863b6950.csv"
LABELS = ROOT / "data" / "labels.csv"
KOI = ROOT / "data" / "koi.csv"
DROP = {"kic", "label", "file", "quarter"}


def load(split_seed=42):
    lab = pd.read_csv(LABELS)
    raw = pd.read_csv(CACHE)
    df = T.add_star_context(lab.merge(raw, on="kic"))
    cols = [c for c in df.columns if c not in DROP]
    first = (df.assign(r=df.quarter.map({q: i for i, q in enumerate(T.FD.ORDER)}))
               .sort_values(["r", "file"]).drop_duplicates("kic").drop(columns="r"))
    first = T.add_star_context(first)
    stars = first[first.label != "candidate"][["kic", "label"]]
    tr, te = train_test_split(stars, test_size=0.25, stratify=stars.label, random_state=split_seed)
    return df, first, tr, te, cols


def _agg(rows, cols, context=None):
    g = rows.groupby("kic", sort=False)
    a = g[cols].agg(["mean", "std", "median", "min", "max"])
    a.columns = [f"{x}_{y}" for x, y in a.columns]
    a["n_quarters"] = g.size()
    b = rows.loc[g.bls_snr.idxmax(), ["kic"] + cols].set_index("kic").add_prefix("best_")
    l = rows.loc[g.ls_power.idxmax(), ["kic"] + cols].set_index("kic").add_prefix("lsbest_")
    out = a.join(b).join(l)
    for t in (3, 5, 10, 20):
        out[f"n_bls_snr_gt{t}"] = g.bls_snr.apply(lambda s: int((s > t).sum()))
    out["n_bls_depth_gt1pct"] = g.bls_log_depth.apply(lambda s: int((10 ** s > 0.01).sum()))
    out["n_odd_even_gt3"] = g.odd_even.apply(lambda s: int((s > 3).sum()))
    out["n_secondary_gt3"] = g.secondary.apply(lambda s: int((s > 3).sum()))
    out["n_ingress_gt_0p3"] = g.ingress_frac.apply(lambda s: int((s > 0.3).sum()))
    out["mean_abs_bls_period_jump"] = g.bls_log_period.apply(
        lambda s: float(np.abs(np.diff(s)).mean()) if len(s) > 1 else np.nan)
    out["mean_abs_ls_period_jump"] = g.ls_log_period.apply(
        lambda s: float(np.abs(np.diff(s)).mean()) if len(s) > 1 else np.nan)
    # Ratios and interactions that are hard for a tree to build from many correlated columns.
    q = rows.assign(
        p_share=rows.ls_power_pmode / (rows.ls_power_pmode + rows.ls_power_gmode + 1e-9),
        p_minus_g=rows.ls_power_pmode - rows.ls_power_gmode,
        bls_ls_dlogp=rows.bls_log_period - rows.ls_log_period,
        depth_over_rms=rows.bls_log_depth - rows.flat_log_rms,
        odd_sec=np.maximum(rows.odd_even, rows.secondary),
        transit_strength=rows.bls_snr * (1 - rows.ingress_frac.clip(0, 1)),
    )
    d = q.bls_ls_dlogp
    q["bls_ls_harm"] = np.minimum.reduce([d.abs(), (d - np.log10(2)).abs(), (d + np.log10(2)).abs()])
    q["bls_ls_abs"] = d.abs()
    gq = q.groupby("kic", sort=False)
    for c in ("p_share", "p_minus_g", "bls_ls_dlogp", "depth_over_rms", "odd_sec", "transit_strength",
              "bls_ls_harm", "bls_ls_abs"):
        z = gq[c].agg(["mean", "std", "min", "max"])
        z.columns = [f"{c}_{x}" for x in z.columns]
        out = out.join(z)
    out["n_bls_ls_match_01"] = gq.bls_ls_abs.apply(lambda s: int((s < 0.01).sum()))
    out["n_bls_ls_match_05"] = gq.bls_ls_abs.apply(lambda s: int((s < 0.05).sum()))
    out["n_bls_ls_match_10"] = gq.bls_ls_abs.apply(lambda s: int((s < 0.10).sum()))
    out["n_bls_ls_harm_02"] = gq.bls_ls_harm.apply(lambda s: int((s < 0.02).sum()))
    # depth and signal-to-noise stability across quarters
    gb = gq.bls_log_depth
    out["bls_depth_cv"] = gb.std() / gb.mean().abs().clip(lower=1e-6)
    out["bls_snr_cv"] = gq.bls_snr.std() / gq.bls_snr.mean().abs().clip(lower=1e-6)
    out["bls_period_std"] = gq.bls_log_period.std()
    if context is not None:
        out = out.join(context.set_index("kic")[["label"]])
    return out


def star_features(df, tr, te, cols):
    return _agg(df[df.kic.isin(tr.kic)], cols, tr), _agg(df[df.kic.isin(te.kic)], cols, te)


def _prob_frame(P, cls):
    P = pd.DataFrame(P, columns=cls, index=P.index if hasattr(P, "index") else None)
    return P


def aggregate_proba(P):
    """Per-star summary of quarter-level class probabilities. P is indexed by kic."""
    out = pd.DataFrame(index=P.index.unique())
    g = P.groupby(level=0)
    out = out.join(g.mean().add_prefix("pmean_"))
    out = out.join(g.std().add_prefix("pstd_"))
    out = out.join(g.min().add_prefix("pmin_"))
    out = out.join(g.max().add_prefix("pmax_"))
    ent = -(P.clip(1e-9, 1) * np.log(P.clip(1e-9, 1))).sum(axis=1)
    ent = ent.groupby(level=0)
    out["entropy_mean"] = ent.mean()
    out["entropy_min"] = ent.min()
    top = P.max(axis=1)
    second = np.partition(P.to_numpy(), -2, axis=1)[:, -2]
    margin = top - pd.Series(second, index=P.index)
    out["margin_mean"] = margin.groupby(level=0).mean()
    out["margin_min"] = margin.groupby(level=0).min()
    out["conf_mean"] = top.groupby(level=0).mean()
    out["conf_min"] = top.groupby(level=0).min()
    # per-quarter hard votes
    votes = pd.get_dummies(P.idxmax(axis=1)).groupby(level=0).mean()
    votes = votes.reindex(columns=list(P.columns), fill_value=0.0)
    votes.columns = [f"vote_{c}" for c in votes.columns]
    out = out.join(votes)
    return out


def oof_quarter_proba(train, cols, n_splits=5, max_iter=300, seed=42, blank=True):
    """Star-grouped out-of-fold quarter probabilities for the training stars."""
    cls = None
    pieces = []
    gkf = GroupKFold(n_splits=n_splits)
    for fold, (ti, vi) in enumerate(gkf.split(train, groups=train.kic)):
        tr, va = train.iloc[ti], train.iloc[vi]
        if blank:
            rng = np.random.default_rng(seed + fold)
            X = T._blank_context(tr, cols, rng.random(len(tr)) < 0.4)
        else:
            X = tr[cols]
        model = T.make_model(max_iter=max_iter).fit(X, tr.label)
        cls = list(model.classes_)
        P = pd.DataFrame(model.predict_proba(va[cols]), columns=cls, index=va.kic.values)
        pieces.append(P)
    return pd.concat(pieces).sort_index()


def test_quarter_proba(train, test, cols, max_iter=300, seed=42, blank=True):
    if blank:
        rng = np.random.default_rng(seed)
        X = T._blank_context(train, cols, rng.random(len(train)) < 0.4)
    else:
        X = train[cols]
    model = T.make_model(max_iter=max_iter).fit(X, train.label)
    cls = list(model.classes_)
    P = pd.DataFrame(model.predict_proba(test[cols]), columns=cls, index=test.kic.values)
    return P


def eval_pred(y, pred, kic, koi_path=KOI):
    koi = pd.read_csv(koi_path)
    fp = set(koi.query("koi_disposition == 'FALSE POSITIVE' and koi_fpflag_ss == 1 and koi_fpflag_co == 0").kepid)
    like = ((y == "eclipsing_binary") & pd.Index(kic).isin(fp))
    return T.scores(np.asarray(y), np.asarray(pred), np.asarray(like))
