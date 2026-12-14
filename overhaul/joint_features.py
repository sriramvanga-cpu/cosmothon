"""Per-star features from a stitched multi-quarter transit fit.

Reads the existing quarter .npz files, never changes features.py or the old cache.
Writes overhaul/joint_features.csv. Run with:
  .venv/bin/python overhaul/joint_features.py
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import features as F  # noqa: E402
import train as T  # noqa: E402

OUT = Path(__file__).parent / "joint_features.csv"
NEW = ["joint_log_depth", "joint_log_period", "joint_snr", "joint_duty_cycle", "joint_harmonic_dll",
       "joint_odd_even", "joint_secondary", "joint_period_shift", "joint_n_transits", "joint_detected_frac",
       "joint_depth_scatter", "joint_depth_min_ratio", "joint_depth_max_ratio", "joint_transit_snr_median",
       "joint_hint_snr", "joint_depth_ratio_hint", "joint_snr_ratio_hint"]


def robust(x):
    x = np.asarray(x, float)
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def log_ratio(a, b, eps=1e-7):
    if not (np.isfinite(a) and np.isfinite(b)):
        return np.nan
    return float(np.log10((max(a, 0) + eps) / (max(b, 0) + eps)))


def joint_star(paths, hint, hint_snr, hint_depth):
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
        detected = float(np.mean(depths > 3 * errs))
        snr_med = float(np.median(depths / errs))
    else:
        scatter = min_ratio = max_ratio = detected = snr_med = np.nan
    return {
        "joint_log_depth": np.log10(max(depth, 1e-7)), "joint_log_period": np.log10(period),
        "joint_snr": snr, "joint_duty_cycle": duration / period,
        "joint_harmonic_dll": np.arcsinh(stats["harmonic_delta_log_likelihood"]),
        "joint_odd_even": eb["odd_even"], "joint_secondary": eb["secondary"],
        "joint_period_shift": np.log10(period / hint),
        "joint_n_transits": len(depths), "joint_detected_frac": detected,
        "joint_depth_scatter": scatter, "joint_depth_min_ratio": min_ratio,
        "joint_depth_max_ratio": max_ratio, "joint_transit_snr_median": snr_med,
        "joint_hint_snr": hint_snr,
        "joint_depth_ratio_hint": log_ratio(depth, hint_depth),
        "joint_snr_ratio_hint": log_ratio(snr, hint_snr, 1e-3),
    }


def one(args):
    kic, paths, hint, hint_snr, hint_depth = args
    try:
        return kic, joint_star(paths, hint, hint_snr, hint_depth)
    except Exception as e:  # one broken star should not stop the run
        print(f"skip {kic}: {e}", flush=True)
        return kic, dict.fromkeys(NEW, np.nan)


def main():
    lab = pd.read_csv(ROOT / "data" / "labels.csv")
    df = T.add_star_context(lab.merge(pd.read_csv(ROOT / "data" / "features_q_863b6950.csv"), on="kic"))
    best = df.sort_values("bls_snr").drop_duplicates("kic", keep="last").set_index("kic")
    stars = sorted(lab.kic.unique())
    by_star = {}
    for p in T.FD.LCQ.glob("*.npz"):
        if ".part" not in p.name:
            by_star.setdefault(int(p.stem.split("_")[0]), []).append(str(p))
    tasks = []
    for kic in stars:
        b = best.loc[kic]
        tasks.append((int(kic), sorted(by_star.get(int(kic), [])),
                      10 ** b.bls_log_period, float(b.bls_snr), 10 ** b.bls_log_depth))
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, (kic, feats) in enumerate(pool.map(one, tasks, chunksize=1), 1):
            rows.append({"kic": kic, **feats})
            if i % 500 == 0:
                print(f"{i}/{len(tasks)} stars, {time.time()-t0:.0f}s", flush=True)
    out = pd.DataFrame(rows).set_index("kic")
    out.to_csv(OUT)
    print(f"wrote {OUT} {out.shape} in {time.time()-t0:.0f}s")
    print(out.isna().mean().sort_values(ascending=False).head(8).to_string())


if __name__ == "__main__":
    main()
