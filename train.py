"""Featurize every quarter of every star, train a classifier, test it on held-out stars, draw the report figures.

One sample is one star in one ~90-day quarter. Stars, not quarters, are split into train and test (and into
cross-validation folds), so no star is ever on both sides; a star's call combines its quarters' probabilities
(combine_quarters, which predict.py uses too). Each quarter also carries whether its periods come back in the star's
other quarters (add_star_context, likewise shared).
"""
import argparse
import hashlib
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import astropy
import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.timeseries import BoxLeastSquares
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split

import features as F
import fetch_data as FD

ROOT = Path(__file__).parent
DATA, OUT = ROOT / "data", ROOT / "report"
CLASSES = ["planet", "eclipsing_binary", "delta_scuti", "gamma_dor", "rotation", "quiet"]
COLORS = dict(zip(CLASSES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))  # CVD-validated
COLORS["hybrid"] = "#7b61ff"  # only used by the optional 7-class delta Scuti / gamma Dor variant
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 9, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 150, "savefig.bbox": "tight"})


def featurize(path):
    try:
        with np.load(path) as d:
            quarter = int(d["quarter"])
        return {"file": path.stem, "kic": int(path.stem.split("_")[0]), "quarter": quarter,
                **F.features(*F.clean(path))}
    except Exception as e:  # a broken file costs one quarter, not the run
        print(f"skip {path.name}: {e}")
        return None


# Named after a hash of the feature code, so editing features.py starts a fresh cache instead of mixing versions
CACHE = DATA / f"features_q_{hashlib.sha1((ROOT / 'features.py').read_bytes()).hexdigest()[:8]}.csv"


def same_code(cache):
    """Runs in each worker as it starts: one that loaded a newer features.py would put its rows in the wrong cache."""
    if CACHE != cache:
        raise RuntimeError("features.py changed while featurizing: restart this process")


def featurize_all(files):
    """Features for every quarter file, reusing the ones already in CACHE."""
    have = pd.read_csv(CACHE) if CACHE.exists() else pd.DataFrame({"file": pd.Series(dtype=str)})
    done = set(have.file)
    with ProcessPoolExecutor(initializer=same_code, initargs=(CACHE,)) as pool:
        rows = [r for r in pool.map(featurize, [f for f in files if f.stem not in done], chunksize=16) if r]
    feats = pd.concat([have, pd.DataFrame(rows)], ignore_index=True).astype({"kic": int, "quarter": int})
    if rows:
        feats.to_csv(CACHE.with_suffix(".part.csv"), index=False)
        CACHE.with_suffix(".part.csv").rename(CACHE)
    return feats


def repeats(logp, tol):
    """For each quarter: the share of the star's other quarters whose period (log10 days) matches its own within tol,
    or half or double it. NaN for a star seen in one quarter."""
    if len(logp) < 2:
        return np.full(len(logp), np.nan)
    d = np.abs(logp[:, None] - logp[None, :])
    hit = (d < tol) | (np.abs(d - np.log10(2)) < tol)
    return (hit.sum(1) - hit.diagonal()) / (len(logp) - 1)


CONTEXT = ["ls_period_repeats", "bls_period_repeats"]  # the columns add_star_context writes


def add_star_context(rows):
    """Does each quarter's period come back in the star's other quarters? Spots and eclipses repeat; a noise peak lands
    somewhere new. Needs all of a star's quarters at once, so it sits outside the per-quarter cache. Tolerances ~20% for
    the periodogram (spots evolve, and 90 days can't pin a 25-day period) and ~0.2% for dips (eclipses keep time) best
    split rotation from quiet (AUC 0.90) and binaries from both (0.96) on 112k quarters, Dec 2026. A star seen in one
    quarter gets NaN for both, matching the 40%-blanked training rows."""
    g = rows.groupby("kic", sort=False)
    return rows.assign(ls_period_repeats=g.ls_log_period.transform(lambda s: repeats(s.to_numpy(), 0.08)),
                       bls_period_repeats=g.bls_log_period.transform(lambda s: repeats(s.to_numpy(), 0.001)))


def make_model(max_iter=500, early_stopping=False):
    # Gradient-boosted trees rather than the first version's random forest. On 10,561 stars (star-grouped 5-fold CV,
    # Dec 2026) boosting reached 91.7% balanced accuracy against 89.8% for a 500-tree forest, at 2 MB instead of
    # 133 MB; the forest would reach gigabytes on every quarter. 500 slower rounds beat the defaults by ~0.3 points.
    # Early stopping is done by fit_model below on whole stars, not by sklearn's random quarter split.
    return HistGradientBoostingClassifier(class_weight="balanced", max_iter=max_iter, learning_rate=0.05,
                                          early_stopping=early_stopping, random_state=0)


def _blank_context(rows, cols, blank):
    """Feature matrix with the star-context columns blanked on `blank` rows, as a one-quarter star has them."""
    return rows[cols].assign(**{c: rows[c].where(~blank) for c in CONTEXT if c in cols})


def fit_model(rows, cols, seed=0, max_iter=500, grouped_es=True):
    """Fit with the star context blanked on 40% of rows, as a star seen in one quarter has it.

    Early stopping, when enabled, holds out 10% of the *stars* (stratified) and picks the
    iteration with the lowest validation log loss, then refits on every row. sklearn's own
    early stopping splits quarters at random, so a star's other quarters can sit in the
    validation set; that selects the stopping point on stars already seen.
    """
    rng = np.random.default_rng(seed)
    blank = rng.random(len(rows)) < 0.4
    X = _blank_context(rows, cols, blank)
    if not grouped_es:
        return make_model(max_iter=max_iter).fit(X, rows.label)

    stars = rows[["kic", "label"]].drop_duplicates("kic")
    strat = stars.label if stars.label.value_counts().min() >= 2 else None
    # At least one star per class must reach the validation set, or stratified splitting fails on small quick runs.
    test_size = min(0.5, max(0.1, stars.label.nunique() / max(len(stars), 1)))
    tr, va = train_test_split(stars, test_size=test_size, stratify=strat, random_state=seed)
    tr_rows, va_rows = rows[rows.kic.isin(tr.kic)], rows[rows.kic.isin(va.kic)]
    if va_rows.empty or tr_rows.empty:  # tiny quick-mode samples: no reliable star split
        return make_model(max_iter=max_iter).fit(X, rows.label)
    rng_tr, rng_va = np.random.default_rng(seed + 1), np.random.default_rng(seed + 2)
    first = make_model(max_iter=max_iter).fit(
        _blank_context(tr_rows, cols, rng_tr.random(len(tr_rows)) < 0.4), tr_rows.label)
    va_rows = va_rows[va_rows.label.isin(first.classes_)]  # a class absent from this fold has nothing to score
    if va_rows.empty:
        return make_model(max_iter=max_iter).fit(X, rows.label)
    Xv = _blank_context(va_rows, cols, rng_va.random(len(va_rows)) < 0.4)
    losses = [log_loss(va_rows.label, p, labels=first.classes_) for p in first.staged_predict_proba(Xv)]
    best = int(np.argmin(losses)) + 1
    # Refit on every row: the 10% held out for stopping was only there to choose the iteration.
    return make_model(max_iter=best).fit(X, rows.label)


def star_proba(model, rows, cols, kics):
    """Class probabilities per star from all of that star's quarters, in the order of kics."""
    P = pd.DataFrame(model.predict_proba(rows[cols]), columns=model.classes_, index=rows.kic.values)
    return combine_quarters(P).reindex(kics)


def combine_quarters(P):
    """One row of class probabilities per star (index kic) from P, one row per quarter (index kic): the plain mean.

    Tested on 10,881 stars with ~15 quarters each (star-grouped 5-fold CV, Dec 2026): a geometric mean, power means,
    confidence- or SNR-weighted means and a majority vote all scored within 0.2 points of it (94.3% balanced accuracy),
    and a per-class max lost 0.6. In two thirds of the stars it gets wrong, at most 1 quarter in 4 voted for the
    right class, so no voting rule can rescue them.
    """
    return P.groupby(level=0).mean()


def swaps(y, p, pair=("planet", "eclipsing_binary")):
    """Stars of one class of the pair called the other."""
    y, p = np.asarray(y), np.asarray(p)
    return int((np.isin(y, pair) & np.isin(p, pair) & (y != p)).sum())


def scores(y, p, planet_like):
    """Held-out scores. Balanced accuracy weighs every class equally (rotation + quiet are over half the stars)."""
    y, p = np.asarray(y), np.asarray(p)
    n_like = int(np.asarray(planet_like).sum())
    return {"accuracy": round(float((y == p).mean()), 4), "balanced_accuracy": round(float(balanced_accuracy_score(y, p)), 4),
            "planet_binary_swaps": swaps(y, p),
            "planet_like_binary_recall": round(float((p[planet_like] == "eclipsing_binary").mean()), 4) if n_like else None}


def bootstrap_metrics(y, p, n=2000, seed=0):
    """95% intervals for accuracy and balanced accuracy, resampling stars within each class (keeps rare classes)."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == c) for c in np.unique(y)]
    acc, bal = [], []
    for _ in range(n):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        acc.append(float((y[idx] == p[idx]).mean()))
        bal.append(float(balanced_accuracy_score(y[idx], p[idx])))
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    return {"accuracy_ci95": ci(acc), "balanced_accuracy_ci95": ci(bal)}


def confidence_table(y, P):
    """Accuracy and balanced accuracy if only stars at or above a confidence threshold are answered."""
    y = np.asarray(y)
    pred = P.idxmax(axis=1).to_numpy()
    conf = P.max(axis=1).to_numpy()
    out = []
    for t in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        m = conf >= t
        if not m.any():
            continue
        out.append({"threshold": t, "coverage": round(float(m.mean()), 4),
                    "accuracy": round(float((pred[m] == y[m]).mean()), 4),
                    "balanced_accuracy": round(float(balanced_accuracy_score(y[m], pred[m])), 4)})
    return out


def ambiguity(y, P):
    """How often the top two classes are within 0.2 probability, and the close pair (delta/gamma, rotation/quiet)."""
    y = np.asarray(y)
    top = np.sort(P.to_numpy(), axis=1)
    margin = top[:, -1] - top[:, -2]
    pred = P.idxmax(axis=1).to_numpy()
    close = margin < 0.2
    pairs = {}
    for pair in (("delta_scuti", "gamma_dor"), ("rotation", "quiet")):
        m = np.isin(y, pair) & np.isin(pred, pair) & (y != pred)
        pairs["_".join(pair)] = {"errors": int(m.sum()), "share_of_close_calls": round(float(close[m].mean()), 3) if m.any() else None}
    return {"share_margin_below_0.2": round(float(close.mean()), 4), "pair_errors": pairs}


def calibration(y, P, n_bins=10):
    """Reliability of the star-level probabilities: expected calibration error, Brier score, and the bins."""
    y = np.asarray(y)
    pred = P.idxmax(axis=1).to_numpy()
    conf = P.max(axis=1).to_numpy()
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
    rows, ece = [], 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        rows.append({"lo": round(float(edges[b]), 2), "hi": round(float(edges[b + 1]), 2), "n": int(m.sum()),
                     "confidence": round(float(conf[m].mean()), 4), "accuracy": round(float(correct[m].mean()), 4)})
        ece += float(m.mean()) * abs(float(conf[m].mean()) - float(correct[m].mean()))
    classes = list(P.columns)
    onehot = np.zeros_like(P.to_numpy())
    onehot[np.arange(len(y)), [classes.index(c) for c in y]] = 1
    brier = float(((P.to_numpy() - onehot) ** 2).sum(axis=1).mean())
    return {"ece_10bin": round(ece, 4), "brier": round(brier, 4), "reliability": rows}


def quiet_rotation_scores(held):
    """Held-out quiet/rotation accuracy split by whether the two catalog families agree (labels_disputed.csv)."""
    path = DATA / "labels_disputed.csv"
    if not path.exists() or not held.label.isin(["quiet", "rotation"]).any():
        return None
    status = pd.read_csv(path).drop_duplicates("kic").set_index("kic").status
    qr = held[held.label.isin(["quiet", "rotation"])].copy()
    qr["status"] = qr.kic.map(status)
    out = {}
    for name, mask in (("agreed", qr.status.isin(["agree_quiet", "agree_rotation"])),
                       ("disputed", qr.status.str.startswith("conflict", na=False)),
                       ("not_covered", qr.status.isin(["unknown_quiet", "unknown_rotation"]))):
        g = qr[mask]
        out[name] = {"n": int(len(g)),
                     "accuracy": round(float((g.pred == g.label).mean()), 4) if len(g) else None,
                     "recall": {c: round(float((g[g.label == c].pred == c).mean()), 4)
                                for c in ("quiet", "rotation") if (g.label == c).any()}}
    return out


def environment_info():
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "astropy": astropy.__version__,
            "features_cache": CACHE.name, "generated": time.strftime("%Y-%m-%dT%H:%M:%S")}


def file_hash(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:8] if path and Path(path).exists() else None


def grouped_cv(rows, cols, seed=0):
    """5-fold cross-validation over stars (all quarters of a star stay in one fold); one prediction per star."""
    stars = rows.drop_duplicates("kic")[["kic", "label"]].reset_index(drop=True)
    out = []
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(stars, stars.label)):
        fit = rows[rows.kic.isin(stars.kic[tr])]
        P = star_proba(fit_model(fit, cols, seed=seed), rows[rows.kic.isin(stars.kic[te])], cols, stars.kic[te])
        out.append(stars.iloc[te].assign(pred=P.idxmax(axis=1).values, fold=fold))
    return pd.concat(out)


# Tests added to stop one kind of mix-up each. The ablation cross-validates without each group to see if it earns its place.
GROUPS = {"odd_even_secondary": ["odd_even", "secondary"], "transit_shape": ["ingress_frac"],
          "pulsation_bands": ["ls_power_pmode", "ls_power_gmode"],
          "period_repeats": ["ls_period_repeats", "bls_period_repeats"]}


def cv_scores(cv):
    """grouped_cv's predictions scored overall, per class (recall), and on the mix-ups the GROUPS target."""
    ok = cv.pred == cv.label
    return {"cv_accuracy": round(float(ok.mean()), 3),
            "cv_balanced_accuracy": round(balanced_accuracy_score(cv.label, cv.pred), 3),
            "planet_binary_swaps": swaps(cv.label, cv.pred),
            "delta_scuti_gamma_dor_swaps": swaps(cv.label, cv.pred, ("delta_scuti", "gamma_dor")),
            **{f"recall_{k}": round(float(v), 3) for k, v in ok.groupby(cv.label).mean().items()}}


def ablation(known, cols, cv, seed=0):
    """cv_scores with every feature (cv), then without each group in GROUPS."""
    return {"all_features": cv_scores(cv),
            **{f"without_{g}": cv_scores(grouped_cv(known, [c for c in cols if c not in drop], seed=seed))
               for g, drop in GROUPS.items()}}


def learning_curve(first_train, train, test, held, cols, planet_like, sizes=(150, 450, 1350, 2250)):
    """Same held-out stars, every quarter voting; more training stars, seen in one quarter or in every quarter."""
    out = []
    for n in sizes:
        keep = pd.concat([g.sample(min(len(g), n), random_state=0) for _, g in first_train.groupby("label")]).kic
        for quarters, rows in (("one", first_train), ("all", train)):
            sub = rows[rows.kic.isin(keep)]
            use = [c for c in cols if sub[c].notna().any()]  # one quarter per star leaves the repeats empty
            P = star_proba(fit_model(sub, use), test, use, held.kic)
            out.append({"stars_per_class": n, "train_quarters": quarters, "n_train_rows": len(sub),
                        **scores(held.label, P.idxmax(axis=1), planet_like)})
    return out


def period_recovered(p_bls, kic, koi):
    """BLS found the catalog period (or its 2x / half alias) of any KOI on this star, within 1%."""
    return any(abs(p_bls / p - k) < 0.01 * k for p in koi.loc[koi.kepid == kic, "koi_period"] for k in (0.5, 1, 2))


def fold(t, f, period, t0):
    return ((t - t0) / period + 0.5) % 1 - 0.5, f


def transit_time(t, flat, period):
    return BoxLeastSquares(t, flat).power([period], F.BLS_DURATIONS).transit_time[0]


def binned(x, y, n=100, lo=-0.5, hi=0.5):
    edges = np.linspace(lo, hi, n + 1)
    idx = np.digitize(x, edges) - 1
    med = np.array([np.median(y[idx == i]) if np.any(idx == i) else np.nan for i in range(n)])
    return (edges[:-1] + edges[1:]) / 2, med


def lc_panel(ax_time, ax_fold, row, title):
    """Left: 20 days of normalized flux. Right: folded at BLS period (dips) or periodogram period (variables)."""
    t, f, flat = F.clean(FD.LCQ / f"{row.file}.npz")
    dips = row.get("pred", row.label) in ("planet", "eclipsing_binary")
    color = COLORS.get(row.get("pred", row.label), INK2)
    m = t < t[0] + 20
    ax_time.plot(t[m] - t[0], 1e3 * f[m], ".", ms=1.5, color=color)
    ax_time.set_title(title, loc="left")
    ax_time.set_ylabel("flux (ppt)")
    period = 10 ** (row.bls_log_period if dips else row.ls_log_period)
    y = flat if dips else f
    ph, yy = fold(t, y, period, transit_time(t, flat, period) if dips else t[0])
    ax_fold.plot(ph, 1e3 * yy, ".", ms=1, color=color, alpha=0.35)
    ax_fold.plot(*[a * s for a, s in zip(binned(ph, yy), (1, 1e3))], color=INK, lw=1.2)
    ax_fold.set_title(f"folded at {period:.3f} d ({'BLS' if dips else 'periodogram'})", loc="left", color=INK2)


def figure_cleaning(row):
    d = np.load(FD.LCQ / f"{row.file}.npz")
    t, f, flat = F.clean(FD.LCQ / f"{row.file}.npz")
    bad = ((d["quality"] & F.BAD_QUALITY) != 0) & np.isfinite(d["flux"])
    norm = d["flux"] / np.nanmedian(d["flux"]) - 1
    fig, ax = plt.subplots(4, 1, figsize=(9, 8.5))
    ax[0].plot(d["time"], d["flux"], ".", ms=1, color=INK2, label="kept")
    ax[0].plot(d["time"][bad], d["flux"][bad], "x", ms=4, color="#ec4647", label="bad quality flag")
    ax[0].set_title(f"1. Raw Kepler PDCSAP flux, KIC {row.kic} (Quarter {int(d['quarter'])})", loc="left")
    ax[0].set_ylabel("e-/s")
    ax[0].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)  # above the axes, off the data
    clipped = ~np.isin(d["time"], t) & ~bad & np.isfinite(norm)
    ax[1].plot(t, 1e3 * f, ".", ms=1, color=COLORS["planet"])
    ax[1].plot(t, 1e3 * (f - flat), color=INK, lw=1, label="trend")
    ax[1].plot(d["time"][clipped], 1e3 * norm[clipped], "^", ms=4, color="#ec4647", label="upward spikes clipped")
    ax[1].set_title("2. Normalized, stellar variability kept", loc="left")
    ax[1].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    ax[2].plot(t, 1e3 * flat, ".", ms=1, color=COLORS["planet"])
    ax[2].set_title("3. Flattened (trend removed): input to the transit search", loc="left")
    period = 10 ** row.bls_log_period
    ph, y = fold(t, flat, period, transit_time(t, flat, period))
    hours = ph * period * 24
    ax[3].plot(hours, 1e3 * y, ".", ms=1.5, color=COLORS["planet"], alpha=0.4)
    bx, by = binned(hours, y, 96, -12, 12)  # 15-minute bins
    ax[3].plot(bx, 1e3 * by, color=INK, lw=1.2)
    ax[3].set_xlim(-12, 12)
    ax[3].set_title(f"4. Folded at the BLS period, {period:.4f} d: the transit appears", loc="left")
    ax[3].set_xlabel("hours from mid-transit")
    for a in ax[1:3]:
        a.set_ylabel("ppt")
    ax[0].set_xlabel("time (BKJD days)")
    ax[2].set_xlabel("time (BKJD days)")
    fig.tight_layout()
    fig.savefig(OUT / "cleaning.png")
    (OUT / "cleaning.json").write_text(json.dumps({
        "kic": int(row.kic), "quarter": int(d["quarter"]), "period": round(float(period), 4),
        "depth_ppt": round(float(1e3 * 10 ** row.bls_log_depth), 3)}))


def figure_gallery(rows, name, titles):
    fig, ax = plt.subplots(len(rows), 2, figsize=(10, 1.9 * len(rows)), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = np.atleast_2d(ax)
    for i, (row, title) in enumerate(zip(rows, titles)):
        lc_panel(ax[i, 0], ax[i, 1], row, title)
    ax[-1, 0].set_xlabel("days")
    ax[-1, 1].set_xlabel("phase")
    fig.tight_layout()
    fig.savefig(OUT / name)


def figure_confusion(cm):
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    frac = np.divide(cm, cm.sum(1, keepdims=True), out=np.zeros_like(cm, dtype=float),
                     where=cm.sum(1, keepdims=True) != 0)
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if frac[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true (catalog)")
    ax.set_title("Held-out stars: counts (shade = row fraction)", loc="left")
    fig.savefig(OUT / "confusion.png")


def figure_importance(model, X, y):
    """Permutation importance on held-out quarters: how much balanced accuracy drops when one feature is shuffled."""
    r = permutation_importance(model, X, y, scoring="balanced_accuracy", n_repeats=3, random_state=0)
    imp = pd.Series(r.importances_mean, X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(5.8, 5))
    ax.barh(imp.index, imp.values, color=COLORS["planet"], height=0.7)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("drop in held-out balanced accuracy when shuffled")
    ax.set_title("Which features the model relies on", loc="left")
    fig.savefig(OUT / "importance.png")
    (OUT / "importance.json").write_text(json.dumps(
        [{"feature": str(k), "drop": round(float(v), 4)} for k, v in imp.sort_values(ascending=False).items()]))


def figure_learning_curve(lc):
    """Same held-out stars; x = training stars per class, lines = one quarter vs every quarter per training star.
    One measure per panel: their scales differ, so they never share an axis."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.8))
    for ax, key, scale, title in [(axes[0], "balanced_accuracy", 100, "Held-out balanced accuracy, %"),
                                  (axes[1], "planet_binary_swaps", 1, "Held-out planet\u2013binary mix-ups")]:
        for q, name, color in (("one", "one quarter per star", INK2), ("all", "every quarter", COLORS["planet"])):
            pts = [r for r in lc if r["train_quarters"] == q]
            x, y = [r["stars_per_class"] for r in pts], [scale * r[key] for r in pts]
            ax.plot(x, y, "-o", color=color, lw=2, ms=6, mec="white", mew=1.5, label=name)
            ax.annotate(f"{y[-1]:.1f}" if scale > 1 else f"{y[-1]:.0f}", (x[-1], y[-1]), textcoords="offset points",
                        xytext=(7, 0), va="center", color=INK, fontsize=8)  # label the line ends only
        ax.set_xscale("log")
        ax.set_xticks(x, [str(v) for v in x])
        ax.minorticks_off()
        ax.set_xlabel("training stars per class (at most)")
        ax.set_title(title, loc="left")
        ax.margins(x=0.12, y=0.25)
    first = lc[0]
    axes[0].annotate("first version", (first["stars_per_class"], 100 * first["balanced_accuracy"]),
                     textcoords="offset points", xytext=(4, -15), color=INK2, fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "learning.png")


def write_hero(df):
    """Real light-curve snippets, one clear-cut star per class, for the header of the report page."""
    out = []
    specs = [("planet", "bls_snr", 3.5), ("eclipsing_binary", "bls_snr", 2.5), ("delta_scuti", "ls_power", 1.5),
             ("gamma_dor", "log_amp", 8), ("rotation", "log_amp", 30), ("quiet", "log_rms", 8),
             ("hybrid", "ls_power", 2)]
    for c, key, span in specs:
        g = df[df.label == c]
        if g.empty:  # the 6-class run has no hybrid stars
            continue
        if c == "eclipsing_binary":  # a detached system (box-shaped eclipses, P > 1 d) reads best at a glance
            g = g[(g.bls_harmonic_dll < 0) & (g.bls_log_period > 0)]
        if c == "delta_scuti":  # strongest pulsation slower than ~2 h, so 30-min sampling shows a wave, not a zigzag
            g = g[g.ls_log_period > -1.1]
        if g.empty:
            continue
        g = g.sort_values(key)
        # quiet: a typical star; loud variables: the 95th percentile, because the very loudest are label errors
        # (KIC 3864443, "spotted" with a 0.49-day, 95% swing, is a pulsator such as an RR Lyrae star)
        r = g.iloc[{"quiet": len(g) // 2, "gamma_dor": int(0.95 * len(g)), "rotation": int(0.95 * len(g))}.get(c, -1)]
        t, f, _ = F.clean(FD.LCQ / f"{r.file}.npz")
        span *= 10 ** r.bls_log_period if c in ("planet", "eclipsing_binary") else 1  # planets/EBs: n periods
        m = t < t[0] + span
        scale = np.percentile(np.abs(f[m]), 99.5)
        out.append({"label": c, "kic": int(r.kic), "days": round(float(span), 1), "amp_ppt": round(1e3 * scale, 2),
                    "t": np.round(t[m] - t[0], 3).tolist(), "y": np.round(f[m] / scale, 3).tolist()})
    (OUT / "hero.json").write_text(json.dumps(out, separators=(",", ":")))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, default=DATA / "labels.csv", help="CSV with kic,label")
    p.add_argument("--split-labels", type=Path, default=None,
                   help="labels used only to choose the train/test stars, so a relabeled variant keeps the same split")
    p.add_argument("--quick", type=int, default=0, help="stars per class for a smoke run; 0 = full run")
    p.add_argument("--skip-cv", action="store_true")
    p.add_argument("--skip-ablation", action="store_true")
    p.add_argument("--skip-learning-curve", action="store_true")
    p.add_argument("--skip-figures", action="store_true")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--model", type=Path, default=None, help="where to save the fitted model")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-iter", type=int, default=500)
    p.add_argument("--no-grouped-es", action="store_true",
                   help="use sklearn's random quarter-level early stopping (the old behavior)")
    return p.parse_args(argv)


def main(argv=None):
    global OUT
    args = parse_args(argv)
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    lab = pd.read_csv(args.labels)
    koi = pd.read_csv(DATA / "koi.csv")
    labeled = set(lab.kic)
    files = [f for f in sorted(FD.LCQ.glob("*.npz")) if ".part" not in f.name and int(f.stem.split("_")[0]) in labeled]
    assert np.allclose(repeats(np.log10([10, 10.5, 5, 3.3]), 0.08), [2 / 3, 2 / 3, 2 / 3, 0])  # 10.5: within 20%; 5: half
    df = add_star_context(lab.merge(featurize_all(files), on="kic"))  # one row per star and quarter
    missing = sorted(labeled - set(df.kic))
    if missing:
        print(f"warning: {len(missing)} labeled stars have no usable quarters (e.g. {missing[:3]})")
    cols = [c for c in df.columns if c not in ("kic", "label", "file", "quarter")]
    rank = {q: i for i, q in enumerate(FD.ORDER)}
    # One quarter per star (the first version's quarter where the star has it): figures and the one-quarter baseline
    first = df.assign(r=df.quarter.map(rank)).sort_values(["r", "file"]).drop_duplicates("kic").drop(columns="r")
    first = add_star_context(first)  # alone, a quarter has nothing to repeat: the one-quarter baseline sees no context
    best = df.sort_values("bls_snr").drop_duplicates("kic", keep="last").set_index("kic")  # each star's clearest dip

    # A relabeled variant can keep the original split by reading the original labels here.
    stars = first[first.label != "candidate"][["kic", "label"]]
    if args.split_labels:
        split_map = pd.read_csv(args.split_labels).drop_duplicates("kic").set_index("kic").label
        stars = stars.assign(label=stars.kic.map(split_map).fillna(stars.label))
    if args.quick:
        n = max(args.quick, 10)
        stars = pd.concat([g.sample(min(len(g), n), random_state=0) for _, g in stars.groupby("label")])
        keep = set(stars.kic) | set(lab.loc[lab.label == "candidate", "kic"])
        first = first[first.kic.isin(keep)].reset_index(drop=True)
        df_eval = df[df.kic.isin(keep)]
        best = best[best.index.isin(keep)]
    else:
        df_eval = df
    # Keep the class order used by the report; append a new class such as "hybrid" if the labels have one.
    present = set(lab.label) - {"candidate"}
    CLASSES[:] = [c for c in CLASSES if c in present] + sorted(present - set(CLASSES))

    strat = stars.label if stars.label.value_counts().min() >= 2 else None
    train_s, test_s = train_test_split(stars, test_size=0.25, stratify=strat, random_state=args.seed)
    known = df_eval[df_eval.label != "candidate"]
    if args.quick:
        known = known[known.kic.isin(stars.kic)]
    train, test = known[known.kic.isin(train_s.kic)], known[known.kic.isin(test_s.kic)]
    if train.empty or test.empty:
        raise SystemExit("train or test split is empty; use a larger --quick")
    model = fit_model(train, cols, seed=args.seed, max_iter=args.max_iter, grouped_es=not args.no_grouped_es)
    model_path = args.model or (DATA / ("model_quick.joblib" if args.quick else "model.joblib"))
    joblib.dump(model, model_path)
    held = first[first.kic.isin(test_s.kic)].reset_index(drop=True)  # held-out stars, one row each
    P = star_proba(model, test, cols, held.kic)
    held = held.assign(pred=P.idxmax(axis=1).values, conf=P.max(axis=1).values)
    # Kepler candidates later shown to be eclipses of the target star: binaries that first passed as planets
    fp = set(koi.query("koi_disposition == 'FALSE POSITIVE' and koi_fpflag_ss == 1 and koi_fpflag_co == 0").kepid)
    planet_like = ((held.label == "eclipsing_binary") & held.kic.isin(fp)).values
    one = star_proba(model, first[first.kic.isin(held.kic)], cols, held.kic)  # each held-out star seen in one quarter

    do_cv = not args.skip_cv and not args.quick
    cv = grouped_cv(known, cols, seed=args.seed) if do_cv else None
    cm = confusion_matrix(held.label, held.pred, labels=CLASSES)
    planets = best.loc[held.kic[held.label == "planet"]].reset_index() if (held.label == "planet").any() else pd.DataFrame()
    if len(planets):
        planets["recovered"] = [period_recovered(10 ** r.bls_log_period, r.kic, koi) for r in planets.itertuples()]
    metrics = {
        "n_stars": {k: int(v) for k, v in first.label.value_counts().items()},
        "n_quarters": {k: int(v) for k, v in df_eval.label.value_counts().items()},
        "n_train": len(train_s), "n_test": len(test_s), "n_train_quarters": len(train), "n_test_quarters": len(test),
        "test_accuracy": round(float((held.pred == held.label).mean()), 4),
        "test_scores": scores(held.label, held.pred, planet_like),
        "test_scores_one_quarter": scores(held.label, one.idxmax(axis=1), planet_like),
        "test_quarter_accuracy": round(float((model.predict(test[cols]) == test.label).mean()), 4),
        "test_planet_like_binaries": int(planet_like.sum()),
        "test_ci95": bootstrap_metrics(held.label, held.pred),
        "test_confidence": confidence_table(held.label, P),
        "test_ambiguity": ambiguity(held.label, P),
        "test_calibration": calibration(held.label, P),
        "test_quiet_rotation": quiet_rotation_scores(held),
        "per_class": {k: {m: round(v[m], 3) for m in ("precision", "recall", "f1-score")} for k, v in
                      classification_report(held.label, held.pred, labels=CLASSES, output_dict=True).items()
                      if k in CLASSES},
        "test_confusion": {"labels": CLASSES, "matrix": cm.tolist()},
        "test_planets_period_recovered": round(float(planets.recovered.mean()), 4) if len(planets) else None,
        "environment": environment_info(), "quick": args.quick, "seed": args.seed,
        "labels": str(args.labels), "split_labels": str(args.split_labels) if args.split_labels else None,
        "labels_sha1": file_hash(args.labels), "split_labels_sha1": file_hash(args.split_labels),
        "n_features": len(cols), "model_file": str(model_path),
    }
    if cv is not None:
        fold_acc = cv.assign(ok=cv.pred == cv.label).groupby("fold").ok.mean()
        metrics["cv5_accuracy"] = [round(fold_acc.mean(), 3), round(fold_acc.std(), 3)]
        if not args.skip_ablation:
            metrics["ablation_cv5"] = ablation(known, cols, cv, seed=args.seed)
    if not args.skip_learning_curve and not args.quick:
        metrics["learning_curve"] = learning_curve(first[first.kic.isin(train_s.kic)], train, test, held, cols, planet_like)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "learning_curve"}, indent=2))
    if metrics.get("learning_curve"):
        print(pd.DataFrame(metrics["learning_curve"]).to_string(index=False))

    # Unconfirmed KOI candidates: the model never saw them; what does it think they are?
    cand = first[first.label == "candidate"][["kic"]].reset_index(drop=True)
    Pc = star_proba(model, df[df.label == "candidate"], cols, cand.kic)
    names = koi.sort_values("koi_model_snr", ascending=False).drop_duplicates("kepid").set_index("kepid")
    cand = cand.assign(pred=Pc.idxmax(axis=1).values, p_planet=Pc["planet"].values, koi=cand.kic.map(names.kepoi_name),
                       catalog_period=cand.kic.map(names.koi_period), bls_period=10 ** best.bls_log_period[cand.kic].values)
    top2 = np.sort(Pc.to_numpy(), axis=1)[:, -2:]
    cand["margin"] = np.round(top2[:, 1] - top2[:, 0], 3)
    cand["uncertain"] = (Pc.max(axis=1).values < 0.6) | (cand.margin < 0.2).values
    cand["period_match"] = [period_recovered(r.bls_period, r.kic, koi) for r in cand.itertuples()]
    cand = cand.sort_values("p_planet", ascending=False)
    cand[["kic", "koi", "pred", "p_planet", "margin", "uncertain", "catalog_period", "bls_period", "period_match"]].to_csv(
        OUT / "candidates.csv", index=False)
    print(cand.pred.value_counts().to_string())
    print(f"uncertain candidate calls (confidence < 0.6 or top-two margin < 0.2): {int(cand.uncertain.sum())} of {len(cand)}")
    metrics["n_candidates"] = int(len(cand))
    metrics["n_uncertain_candidates"] = int(cand.uncertain.sum())
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    if args.skip_figures:
        return metrics
    # Figures: each star is drawn from one quarter (its clearest dip for candidates, its first-version quarter otherwise)
    write_hero(first[first.label != "candidate"])
    figure_confusion(cm)
    if metrics.get("learning_curve"):
        figure_learning_curve(metrics["learning_curve"])
    figure_importance(model, test[cols], test.label)
    # most variable host whose transit was clearly found: shows why flattening matters
    clean_planets = planets[planets.recovered & (planets.bls_snr > 20)] if len(planets) else planets
    if len(clean_planets):
        figure_cleaning(clean_planets.sort_values("log_rms").iloc[-1])
    right = [g.sort_values("conf").iloc[-1] for c in CLASSES
             if len(g := held[(held.label == c) & (held.pred == c)])]
    if right:
        (OUT / "classes.json").write_text(json.dumps(
            [{"kic": int(r.kic), "label": r.label, "pred": r.pred, "conf": round(float(r.conf), 3)} for r in right]))
        figure_gallery(right, "classes.png",
                       [f"{r.label}: KIC {r.kic}, predicted {r.pred} (p={r.conf:.2f})" for r in right])
    wrong = held[held.label != held.pred].sort_values("conf", ascending=False).head(4)
    if len(wrong):
        (OUT / "mistakes.json").write_text(json.dumps(
            [{"kic": int(r.kic), "label": r.label, "pred": r.pred, "conf": round(float(r.conf), 3)}
             for _, r in wrong.iterrows()]))
        figure_gallery([r for _, r in wrong.iterrows()], "mistakes.png",
                       [f"KIC {r.kic}: catalog says {r.label}, model says {r.pred} (p={r.conf:.2f})"
                        for _, r in wrong.iterrows()])
    crow = best.loc[cand.kic].reset_index().assign(pred=cand.pred.values, p_planet=cand.p_planet.values,
                                                   koi=cand.koi.values)
    top = [r for _, r in pd.concat([crow.head(3), crow.tail(2)]).iterrows()]  # most and least planet-like
    figure_gallery(top, "candidates.png", [f"{r.koi} (KIC {r.kic}, unconfirmed): predicted {r.pred}, "
                                           f"P(planet)={r.p_planet:.2f}" for r in top])
    return metrics


if __name__ == "__main__":
    main()
