"""ARCHIVED v1 experiment (879 stars, one quarter per star). It reads `data/lc/{kic}.npz` and
`data/features.csv`, which belong to the first version; the current pipeline uses `data/lcq` and
`data/features_q_<hash>.csv`. Kept for the record; see `experiments/README.md`.

Compare ways to score the planet-vs-binary tests (odd/even dip depths, secondary eclipse) on the real stars.

A        pure sigma at the coarse BLS fit
B        ratio to the transit depth (no error bars)
C        sigma with a 5%-of-depth floor (what features.py uses)
D        pure sigma after refining period, duration and transit time on a fine grid
D+beta   D with error bars inflated for red (time-correlated) noise, Pont+ 2006 style
D+C      D with C's 5%-of-depth floor
E        physical transit fit (trapezoid, smeared by the 29.4-min exposure); odd vs even judged against the
         transit-to-transit scatter of per-transit depths; secondary searched at EVERY phase, look-elsewhere corrected
E+shape  E plus what the fit gives for free: ingress fraction (V vs U shape), secondary/primary depth, secondary phase
C+ingress  the current tests plus only the fit's ingress fraction (the one shape number that carries the gain)
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares
from scipy.optimize import least_squares
from scipy.stats import norm, ttest_ind
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import features as F
import train as T

TESTS = ["A", "B", "C", "D", "D+beta", "D+C", "E"]
MODELS = ["none"] + TESTS + ["E+shape", "C+ingress"]
SHAPE = ["ingress_frac", "sec_ratio", "sec_phase_offset"]
EXTRA = {"+shape": SHAPE, "+ingress": ["ingress_frac"]}  # model-only variants: a test variant plus fit features
EXPOSURE = 0.0204340  # Kepler long-cadence integration time, days
SUB = ((np.arange(7) + 0.5) / 7 - 0.5) * EXPOSURE  # 7 sub-exposures model how one exposure smears the ingress


def tests(stats, floor=0.0, beta=1.0, ratio=False):
    (d, _), (o, eo), (e, ee), (s, es) = (stats[k] for k in ("depth", "depth_odd", "depth_even", "depth_phased"))
    with np.errstate(divide="ignore", invalid="ignore"):
        if ratio:
            oe, sec = abs(o - e) / abs(d), s / abs(d)
        else:
            fl = floor * abs(d)
            oe = abs(o - e) / np.sqrt((beta * eo) ** 2 + (beta * ee) ** 2 + fl**2)
            sec = s / np.hypot(beta * es, fl)
    return [float(x) if np.isfinite(x) else np.nan for x in (oe, sec)]


def red_noise_beta(t, flat, period, dur, t0):
    """How much worse than white noise the scatter gets when averaged over one transit duration (>= 1)."""
    ph = ((t - t0) / period + 0.25) % 0.5 - 0.25  # phase distance to the nearer of primary / secondary
    oot = flat[np.abs(ph) * period > dur]  # away from both eclipse windows
    n = max(2, round(dur / np.median(np.diff(t))))
    m = oot.size // n
    if m < 3:  # junk detection whose "eclipse" windows cover the whole orbit: no out-of-eclipse data to measure
        return 1.0
    return max(1.0, oot[: m * n].reshape(m, n).mean(1).std() / (oot.std() / np.sqrt(n)))


def drop(dt, t14, fin):
    """Trapezoid transit: 0 outside, 1 at full depth; fin = ingress time / total duration (0.5 = V-shaped)."""
    return np.clip((t14 / 2 - np.abs(dt)) / (fin * t14), 0, 1)


def profile(t, t0, period, t14, fin):
    dt = (t[:, None] + SUB - t0 + period / 2) % period - period / 2
    return drop(dt, t14, fin).mean(1)


def option_e(t, y, period, t0, dur, depth0):
    half = min(max(3 * dur, 0.15), 0.45 * period)  # fit window half-width: the transit plus baseline either side
    near = np.abs((t - t0 + period / 2) % period - period / 2) < half
    tn, yn = t[near], y[near]
    lo = np.array([t0 - dur / 2, period * (1 - 5e-4), 0, 0.01, 0.02, -1])  # last: baseline offset
    hi = np.array([t0 + dur / 2, period * (1 + 5e-4), 1, half, 0.5, 1])
    x0 = np.clip([t0, period, depth0, 1.1 * dur, 0.2, 0], lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))
    fit = least_squares(lambda p: yn - p[5] + p[2] * profile(tn, p[0], p[1], p[3], p[4]), x0, bounds=(lo, hi),
                        x_scale="jac")
    t0, period, depth, t14, fin, _ = fit.x

    # Odd vs even: fit each transit's own depth (with a local baseline), then compare the two groups against their
    # transit-to-transit scatter, which already contains every systematic (spots, sampling, detrending, timing).
    p = profile(t, t0, period, t14, fin)
    epoch = np.round((t - t0) / period).astype(int)
    need = max(2.0, 0.5 * t14 * (1 - fin) / EXPOSURE)  # at least half of a full transit's full-depth cadences
    odd, even = [], []
    for e in np.unique(epoch):
        m = (epoch == e) & (np.abs(t - t0 - e * period) < half)
        if (p[m] > 0.5).sum() >= need:
            (odd if e % 2 else even).append(np.linalg.lstsq(np.c_[np.ones(m.sum()), -p[m]], y[m], rcond=None)[0][1])
    oe = np.nan
    if len(odd) >= 2 and len(even) >= 2:
        oe = norm.isf(max(ttest_ind(odd, even, equal_var=False).pvalue / 2, 1e-300))

    # Secondary at any phase: slide the primary's own shape around the orbit, measure the best-fit depth at each
    # phase, and judge the deepest one against the scatter of all the others (red noise included).
    nb = max(32, int(np.ceil(8 * period / t14)))  # phase bins of ~1/8 transit duration
    w = period / nb
    b = (((t - t0) / period % 1) * nb).astype(int) % nb
    S, N = np.bincount(b, y, nb), np.bincount(b, minlength=nb).astype(float)
    k = np.arange(-int(t14 / 2 / w) - 1, int(t14 / 2 / w) + 2)
    pk = drop(k * w, t14, fin)
    num = sum(q * np.roll(S, -j) for q, j in zip(pk, k))
    den = sum(q * q * np.roll(N, -j) for q, j in zip(pk, k))
    with np.errstate(divide="ignore", invalid="ignore"):
        dep = -num / den
    ok = (np.minimum(np.arange(nb), nb - np.arange(nb)) * w > t14) & (den > 0)  # clear of the primary
    sec, extra = np.nan, {"ingress_frac": fin, "sec_ratio": np.nan, "sec_phase_offset": np.nan}
    noise = F.robust_std(dep[ok]) if ok.sum() >= 8 else 0
    if noise > 0:
        z = (dep - np.median(dep[ok])) / noise
        c = np.flatnonzero(ok)[np.argmax(z[ok])]
        trials = max(1.0, ok.sum() * w / t14)  # independent places a secondary could hide
        sec = norm.isf(np.clip(trials * norm.sf(z[c]), 1e-300, 0.5))  # look-elsewhere corrected; 0 = nothing there
        extra.update(sec_ratio=dep[c] / depth, sec_phase_offset=abs(c / nb - 0.5))
    return oe, sec, extra


def selftest():
    """Fake stars with known answers. Starting guesses are off the way a coarse BLS grid leaves them."""
    rng = np.random.default_rng(1)
    t = np.arange(0, 90, EXPOSURE)
    epoch = np.floor(t / 3 + 0.5).astype(int)

    def star(depths, sec_depth=0.0, sec_phase=0.5):
        y = -depths[epoch] * profile(t, 0.0, 3.0, 0.1, 0.15) - sec_depth * profile(t, 3 * sec_phase, 3.0, 0.1, 0.15)
        return option_e(t, y + 1e-4 * rng.standard_normal(t.size), 3 * 1.0003, 0.012, 0.08, 0.009)

    jitter = 1 + 0.03 * rng.standard_normal(epoch.max() + 1)  # 3% transit-to-transit spread, like spots
    planet = star(0.01 * jitter)
    binary = star(np.where(np.arange(jitter.size) % 2, 0.009, 0.01) * jitter)  # alternate dips differ by only 10%
    eccentric = star(0.01 * jitter, sec_depth=0.001, sec_phase=0.3)
    assert planet[0] < 3 and planet[1] < 3, f"spotted planet must not look like a binary: {planet}"
    assert abs(planet[2]["ingress_frac"] - 0.15) < 0.05, planet
    assert binary[0] > 5, f"10% odd/even difference must be found: {binary}"
    assert eccentric[1] > 5 and abs(eccentric[2]["sec_phase_offset"] - 0.2) < 0.02, eccentric
    print("E self-check ok: planet odd/even {:.1f} sec {:.1f} | binary odd/even {:.1f} | eccentric sec {:.1f} "
          "at phase offset {:.2f}".format(planet[0], planet[1], binary[0], eccentric[1], eccentric[2]["sec_phase_offset"]))


def score_star(kic):
    t, f, flat = F.clean(T.DATA / "lc" / f"{kic}.npz")
    bls = BoxLeastSquares(t, flat, dy=np.full_like(flat, F.robust_std(flat)))
    tic = time.perf_counter()
    r = bls.power(F.BLS_PERIODS, F.BLS_DURATIONS)
    coarse_s = time.perf_counter() - tic
    j = np.argmax(r.power)
    coarse = bls.compute_stats(r.period[j], r.duration[j], r.transit_time[j])

    tic = time.perf_counter()  # D: zoom in around the coarse peak with a far finer period / duration / phase grid
    periods = r.period[j] * (1 + np.linspace(-1e-3, 1e-3, 401))
    r2 = bls.power(periods, np.geomspace(0.02, min(0.5, 0.9 * periods[0]), 40), oversample=20)
    i = np.argmax(r2.power)
    fine = bls.compute_stats(r2.period[i], r2.duration[i], r2.transit_time[i])
    refine_s = time.perf_counter() - tic
    beta = red_noise_beta(t, flat, r2.period[i], r2.duration[i], r2.transit_time[i])
    out = {"kic": kic, "coarse_s": coarse_s, "refine_s": refine_s, "beta": beta,
           "period_shift": abs(r2.period[i] / r.period[j] - 1), "dur_coarse": r.duration[j], "dur_fine": r2.duration[i]}
    for name, st, kw in [("A", coarse, {}), ("B", coarse, {"ratio": True}), ("C", coarse, {"floor": 0.05}),
                         ("D", fine, {}), ("D+beta", fine, {"beta": beta}), ("D+C", fine, {"floor": 0.05})]:
        out[f"{name}_oe"], out[f"{name}_sec"] = tests(st, **kw)

    tic = time.perf_counter()
    try:
        oe, sec, extra = option_e(t, flat, r2.period[i], r2.transit_time[i], r2.duration[i], fine["depth"][0])
    except Exception as err:  # a fit that fails on a junk detection costs that star's E features, not the run
        oe, sec, extra = np.nan, np.nan, dict.fromkeys(SHAPE, np.nan)
        out["e_error"] = repr(err)
    out["e_s"] = time.perf_counter() - tic
    for key, val in {"E_oe": oe, "E_sec": sec, **extra}.items():
        out[key] = float(val) if np.isfinite(val) else np.nan
    return out


def cv_score(df, cols, variant, seed):
    X = df[cols].copy()
    if variant == "none":
        X = X.drop(columns=["odd_even", "secondary"])
    else:
        suffix = next((x for x in EXTRA if variant.endswith(x)), "")
        base = variant.removesuffix(suffix)
        X["odd_even"], X["secondary"] = df[f"{base}_oe"], df[f"{base}_sec"]
        for c in EXTRA.get(suffix, []):
            X[c] = df[c]
    model = RandomForestClassifier(500, class_weight="balanced", min_samples_leaf=2, random_state=0, n_jobs=-1)
    p = cross_val_predict(model, X, df.label, cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    pb = {"planet", "eclipsing_binary"}
    swaps = (df.label.isin(pb) & pd.Series(p).isin(pb) & (df.label.values != p)).sum()
    return (p == df.label.values).mean(), swaps


if __name__ == "__main__":
    selftest()
    feats = pd.read_csv(T.DATA / "features.csv")
    cols = [c for c in feats.columns if c not in ("kic", "label")]
    known = feats[feats.label != "candidate"].reset_index(drop=True)
    with ProcessPoolExecutor() as pool:
        df = known.merge(pd.DataFrame(list(pool.map(score_star, known.kic, chunksize=8))), on="kic")
    assert np.allclose(df.C_oe, df.odd_even, equal_nan=True), "C must reproduce the model's current feature"
    df.to_csv(T.DATA / "eb_test_variants.csv", index=False)

    koi = pd.read_csv(T.DATA / "koi.csv")
    # Clean calibration set: confirmed planets where BLS locked on the catalog period itself (not an alias),
    # so their odd and even transits truly are the same depth and any odd/even "detection" is a false alarm.
    pl = df[df.label == "planet"]
    pl = pl[[any(abs(10**r.bls_log_period / p - 1) < 0.01 for p in koi.loc[koi.kepid == r.kic, "koi_period"])
             for r in pl.itertuples()]]
    eb = df[df.label == "eclipsing_binary"]
    shallow = eb[10**eb.bls_log_depth < 0.01]  # planet-like binaries: dips under 1%
    faint = pl[pl.bls_snr < 100]  # a planet's own secondary (reflected light, < 100 ppm) is invisible at this S/N

    def auc(planets, binaries, v):
        both = pd.concat([planets, binaries])
        return roc_auc_score(both.label == "eclipsing_binary", both[[f"{v}_oe", f"{v}_sec"]].max(axis=1).fillna(0))

    # 10 different CV splits; every variant sees the same splits, so differences between variants are paired
    cv = {v: np.array([cv_score(df, cols, v, seed) for seed in range(10)]) for v in MODELS}
    rows = []
    for v in MODELS:
        test, sigma = v in TESTS, v in TESTS and v != "B"
        d = cv[v][:, 1] - cv["C"][:, 1]
        rows.append({
            "variant": v,
            "planets_oddeven_false_alarm": float((pl[f"{v}_oe"] > 3).mean()) if sigma else np.nan,
            "faint_planets_secondary_false_alarm": float((faint[f"{v}_sec"] > 3).mean()) if sigma else np.nan,
            "binaries_flagged": float(((eb[f"{v}_oe"] > 3) | (eb[f"{v}_sec"] > 3)).mean()) if sigma else np.nan,
            "auc_all_binaries": auc(pl, eb, v) if test else np.nan,
            "auc_shallow_binaries": auc(pl, shallow, v) if test else np.nan,
            "auc_snr<100": auc(faint, eb[eb.bls_snr < 100], v) if test else np.nan,
            "cv_accuracy": cv[v][:, 0].mean(),
            "cv_swaps": cv[v][:, 1].mean(), "cv_swaps_sd": cv[v][:, 1].std(),
            "swaps_vs_C": d.mean(), "swaps_vs_C_sd": d.std(),
        })
    res = pd.DataFrame(rows).set_index("variant")
    res.to_csv(T.OUT / "eb_test_comparison.csv")
    print(f"calibration planets n={len(pl)} (S/N<100: {len(faint)}), binaries n={len(eb)} "
          f"(shallow {len(shallow)}, S/N<100 {int((eb.bls_snr < 100).sum())})")
    print(res.round(3).T.to_string())
    print("\nmedian time per star: coarse BLS {:.2f}s, D refine {:.2f}s, E fit {:.2f}s".format(
        df.coarse_s.median(), df.refine_s.median(), df.e_s.median()))
    print("E odd/even undefined (fewer than 2 usable transits per parity):",
          df[df.E_oe.isna()].label.value_counts().to_dict())
