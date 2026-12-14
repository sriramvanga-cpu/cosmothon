"""Pilot Phase 3: do multi-quarter transit fits earn their place? (read-only experiment)

For a sample of stars, stitch the cached quarter light curves, fit the transit at a
period near the clearest quarter's BLS peak, and measure how consistent the individual
transits are. Optionally subtract a harmonic model at the star's periodogram period
before re-fitting. These are star-level features; they are not written to the main
feature cache and do not change `features.py`.

Run a quick pilot:
  .venv/bin/python experiments/joint_fit.py --per-class 30
Then a larger one:
  .venv/bin/python experiments/joint_fit.py --per-class 150
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent))
import features as F  # noqa: E402
import train as T  # noqa: E402

ROOT = Path(__file__).parent.parent
OUT = ROOT / "report"
NEW = ["joint_log_depth", "joint_log_period", "joint_snr", "joint_duty_cycle", "joint_harmonic_dll",
       "joint_odd_even", "joint_secondary", "joint_period_shift", "joint_n_transits", "joint_detected_frac",
       "joint_depth_scatter", "joint_depth_min_ratio", "joint_depth_max_ratio", "joint_transit_snr_median",
       "detrended_log_depth", "detrended_snr", "detrended_depth_ratio", "detrended_snr_ratio"]
DETRENDED = NEW[-4:]


def robust(x):
    x = np.asarray(x, float)
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def log_ratio(a, b, eps=1e-7):
    """log10((a+eps)/(b+eps)), treating negative fitted depths as zero."""
    if not (np.isfinite(a) and np.isfinite(b)):
        return np.nan
    return float(np.log10((max(a, 0) + eps) / (max(b, 0) + eps)))


def harmonic_model(t, y, period, n_harm=2):
    """Least-squares sine series at `period`; returns the fitted curve."""
    w = 2 * np.pi / period
    X = [np.ones_like(t)]
    for k in range(1, n_harm + 1):
        X += [np.sin(k * w * t), np.cos(k * w * t)]
    X = np.column_stack(X)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return X @ coef


def joint_star(paths, hint, ls_period, ls_power, rms):
    """Joint transit fit and per-transit consistency for one star."""
    ts, fs = [], []
    for path in paths:
        t, _, flat = F.clean(path)
        ts.append(t)
        fs.append(flat)
    t = np.concatenate(ts)
    flat = np.concatenate(fs)
    order = np.argsort(t)
    t, flat = t[order], flat[order]
    fstd = robust(flat)
    if not np.isfinite(fstd) or fstd <= 0:
        fstd = 1e-6
    bls = BoxLeastSquares(t, flat, dy=np.full_like(flat, max(fstd, 1e-6)))
    periods = hint * np.exp(np.linspace(-0.01, 0.01, 41))
    res = bls.power(periods, F.BLS_DURATIONS)
    j = int(np.argmax(res.power))
    period, duration, t0 = res.period[j], res.duration[j], res.transit_time[j]
    stats = bls.compute_stats(period, duration, t0)
    depth, depth_err = stats["depth"]
    snr = depth / depth_err if depth_err > 0 else np.nan
    eb = F.eb_features(stats)

    # Per-transit depths: mean in-transit flux against the flattened baseline (zero).
    phase = ((t - t0 + period / 2) % period) - period / 2
    in_transit = np.abs(phase) < duration / 2
    cycle = np.floor((t - t0) / period).astype(int)
    depths, errs = [], []
    for c in np.unique(cycle[in_transit]):
        m = in_transit & (cycle == c)
        if m.sum() < 2:
            continue
        depths.append(-np.mean(flat[m]))
        errs.append(max(fstd, 1e-6) / np.sqrt(m.sum()))
    depths, errs = np.asarray(depths), np.asarray(errs)
    if len(depths) >= 2 and np.median(depths) > 0:
        med = np.median(depths)
        scatter = robust(depths) / med
        min_ratio, max_ratio = depths.min() / med, depths.max() / med
        detected = np.mean(depths > 3 * errs)
        snr_med = np.median(depths / errs)
    else:
        scatter = min_ratio = max_ratio = detected = snr_med = np.nan

    # Optional detrending: only for clearly variable stars, and only when the stellar
    # period is not the transit period (otherwise the harmonic fit eats the transit).
    det = dict.fromkeys(DETRENDED, np.nan)
    if np.isfinite(ls_period) and ls_period > 0 and rms > 0.002 and ls_power > 0.05:
        if abs(np.log10(ls_period / period)) > 0.01:
            model = harmonic_model(t, flat, ls_period)
            detr = flat - model
            dstd = robust(detr)
            if np.isfinite(dstd) and dstd > 0:
                dbls = BoxLeastSquares(t, detr, dy=np.full_like(detr, max(dstd, 1e-6)))
                dres = dbls.power(np.array([period]), np.array([duration]))
                dstats = dbls.compute_stats(period, duration, t0)
                ddepth, dderr = dstats["depth"]
                dsnr = ddepth / dderr if dderr > 0 else np.nan
                det = {"detrended_log_depth": np.log10(max(ddepth, 1e-7)), "detrended_snr": dsnr,
                       "detrended_depth_ratio": log_ratio(ddepth, depth),
                       "detrended_snr_ratio": log_ratio(dsnr, snr, 1e-3)}
    return {
        "joint_log_depth": np.log10(max(depth, 1e-7)), "joint_log_period": np.log10(period),
        "joint_snr": snr, "joint_duty_cycle": duration / period,
        "joint_harmonic_dll": np.arcsinh(stats["harmonic_delta_log_likelihood"]),
        "joint_odd_even": eb["odd_even"], "joint_secondary": eb["secondary"],
        "joint_period_shift": np.log10(period / hint),
        "joint_n_transits": len(depths), "joint_detected_frac": detected,
        "joint_depth_scatter": scatter, "joint_depth_min_ratio": min_ratio,
        "joint_depth_max_ratio": max_ratio, "joint_transit_snr_median": snr_med,
        **det,
    }


def one(args):
    kic, paths, hint, ls_period, ls_power, rms = args
    try:
        return kic, joint_star(paths, hint, ls_period, ls_power, rms)
    except Exception as e:  # a broken star costs one row, not the pilot
        print(f"skip {kic}: {e}", flush=True)
        return kic, dict.fromkeys(NEW, np.nan)


def build_features(df, best, per_class, seed=0):
    labels = df[["kic", "label"]].drop_duplicates("kic")
    stars = labels[labels.label != "candidate"]
    if per_class:
        stars = pd.concat([g.sample(min(len(g), per_class), random_state=seed) for _, g in stars.groupby("label")])
    keep = set(stars.kic)
    df, best = df[df.kic.isin(keep)].copy(), best[best.index.isin(keep)]
    tasks = []
    for kic in sorted(keep):
        b = best.loc[kic]
        hint = 10 ** b.bls_log_period
        paths = sorted((T.FD.LCQ).glob(f"{kic}_*.npz"))
        tasks.append((kic, [str(p) for p in paths], hint, 10 ** b.ls_log_period, b.ls_power, 10 ** b.log_rms))
    with ProcessPoolExecutor(max_workers=min(8, len(tasks))) as pool:
        rows = list(pool.map(one, tasks, chunksize=1))
    feats = pd.DataFrame([r for _, r in rows], index=[k for k, _ in rows])
    return df.join(feats, on="kic"), stars


def evaluate(df, stars, cols, seed=42, max_iter=500):
    rank = {q: i for i, q in enumerate(T.FD.ORDER)}
    first = df.assign(r=df.quarter.map(rank)).sort_values(["r", "file"]).drop_duplicates("kic").drop(columns="r")
    train_s, test_s = train_test_split(stars, test_size=0.25, stratify=stars.label, random_state=seed)
    known = df[df.label != "candidate"]
    train, test = known[known.kic.isin(train_s.kic)], known[known.kic.isin(test_s.kic)]
    held = first[first.kic.isin(test_s.kic)].reset_index(drop=True)
    old = T.CONTEXT
    one_held = held.copy()
    for c in old + [c for c in NEW if c in one_held]:  # a star seen in one quarter has no star-level context
        one_held[c] = np.nan
    T.CONTEXT = old + [c for c in NEW if c in cols]
    try:
        model = T.fit_model(train, cols, seed=seed, max_iter=max_iter)
        P = T.star_proba(model, test, cols, held.kic)
        P1 = T.star_proba(model, one_held, cols, held.kic)
    finally:
        T.CONTEXT = old
    y = held.label.values
    pred = P.idxmax(axis=1).values
    fp = set(pd.read_csv(T.DATA / "koi.csv").query(
        "koi_disposition == 'FALSE POSITIVE' and koi_fpflag_ss == 1 and koi_fpflag_co == 0").kepid)
    like = ((held.label == "eclipsing_binary") & held.kic.isin(fp)).values
    out = T.scores(y, pred, like)
    out["one_quarter_accuracy"] = T.scores(y, P1.idxmax(axis=1).values, like)["accuracy"]
    out["one_quarter_balanced"] = T.scores(y, P1.idxmax(axis=1).values, like)["balanced_accuracy"]
    out["n_test"] = len(held)
    out["n_features"] = len(cols)
    return out, model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-class", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-iter", type=int, default=500)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    labels = pd.read_csv(T.DATA / "labels.csv").drop_duplicates("kic")
    labeled = set(labels.kic)
    files = [f for f in sorted(T.FD.LCQ.glob("*.npz"))
             if ".part" not in f.name and int(f.stem.split("_")[0]) in labeled]
    df = T.add_star_context(labels.merge(T.featurize_all(files), on="kic"))
    best = df.sort_values("bls_snr").drop_duplicates("kic", keep="last").set_index("kic")
    base_cols = [c for c in df.columns if c not in ("kic", "label", "file", "quarter")]
    df, stars = build_features(df, best, args.per_class, args.seed)
    variants = [("baseline", base_cols), ("joint", base_cols + [c for c in NEW[:14] if c in df]),
                ("joint+detrend", base_cols + [c for c in NEW if c in df])]
    rows = []
    for name, cols in variants:
        score, model = evaluate(df, stars, cols, seed=args.seed, max_iter=args.max_iter)
        rows.append({"variant": name, **score})
        print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    path = args.out or OUT / f"joint_features_pilot_{args.per_class}.csv"
    out.to_csv(path, index=False)
    print(f"\nwrote {path}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
