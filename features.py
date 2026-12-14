"""Clean a Kepler light curve and turn it into a fixed-length feature vector."""
import numpy as np
from astropy.timeseries import BoxLeastSquares, LombScargle
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
from scipy.stats import kurtosis, skew

WINDOW = 49  # cadences in ~1 day at 29.4 min: longer than any transit we look for, shorter than spot evolution
BLS_PERIODS = np.exp(np.linspace(np.log(0.3), np.log(20), 20000))  # log grid = constant phase drift per period
# Kepler quality bits that mean bad data (lightkurve "default"). Mild flags like rolling-band are kept:
# requiring quality == 0 would drop half the cadences on some CCD modules.
BAD_QUALITY = 1130799
BLS_DURATIONS = [0.04, 0.08, 0.125, 0.2, 0.25]  # days, ~1 h to 6 h (BLS needs max duration < min period)
EXPOSURE = 0.0204340  # Kepler long-cadence integration time, days
SUB = ((np.arange(7) + 0.5) / 7 - 0.5) * EXPOSURE  # 7 sub-exposures model how one exposure smears the ingress


def robust_std(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def clean(path):
    """Return time, normalized flux (keeps stellar variability) and flattened flux (for the transit search)."""
    d = np.load(path)
    ok = ((d["quality"] & BAD_QUALITY) == 0) & np.isfinite(d["time"]) & np.isfinite(d["flux"])
    t, f = d["time"][ok].astype(float), d["flux"][ok].astype(float)
    f = f / np.median(f) - 1  # relative flux, so bright and faint stars compare
    # Clip only UPWARD single-cadence spikes (cosmic rays): dips are the signal we hunt. A spike stands above BOTH
    # neighbours; testing against a running median instead also clips real peaks of pulsating/spotted stars.
    sigma = robust_std(np.diff(f)) / np.sqrt(2)
    above = np.r_[0, np.minimum(f[1:-1] - f[:-2], f[1:-1] - f[2:]), 0]
    t, f = t[above < 5 * sigma], f[above < 5 * sigma]
    # Running median ignores transits; smoothing it (Savitzky-Golay keeps the curvature of spots) stops it copying
    # locally monotonic data point-for-point, which on bright smooth rotators left the flattened flux exactly 0.
    trend = savgol_filter(median_filter(f, WINDOW, mode="nearest"), WINDOW // 2, 2, mode="nearest")
    return t, f, f - trend


def eb_features(stats):
    """Planet vs eclipsing-binary tests from BLS compute_stats. Each depth is a (value, error) pair.

    Useful keys: stats["depth"] (all dips), stats["depth_odd"] / stats["depth_even"] (alternate dips),
    stats["depth_phased"] (flux drop half a period after the dip, where a secondary eclipse would sit).
    Must return the keys "odd_even" and "secondary" (train.py measures the model with and without them).
    """
    (odd, e_odd), (even, e_even), (sec, e_sec) = stats["depth_odd"], stats["depth_even"], stats["depth_phased"]
    # In units of error bars, so faint noisy stars don't fake a signal; plus a 5%-of-depth floor, because BLS's
    # coarse period/duration grid leaves a few-% mismatch that tiny error bars on bright stars call "significant".
    floor = 0.05 * abs(stats["depth"][0])
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {"odd_even": abs(odd - even) / np.sqrt(e_odd**2 + e_even**2 + floor**2),
               "secondary": sec / np.hypot(e_sec, floor)}
    # An empty odd/even/phase-0.5 bin gives x/0: NaN lets the forest route it, inf would crash the fit.
    return {k: float(v) if np.isfinite(v) else np.nan for k, v in out.items()}


def trapezoid(t, t0, period, t14, fin):
    """Transit shape averaged over each exposure: 0 outside, 1 at full depth. fin = ingress time / total duration."""
    dt = (t[:, None] + SUB - t0 + period / 2) % period - period / 2
    return np.clip((t14 / 2 - np.abs(dt)) / (fin * t14), 0, 1).mean(1)


def ingress_frac(bls, t, flat, period):
    """Fraction of the dip spent going in or out: ~0.1-0.2 for a planet's flat-bottomed U, toward 0.5 for the V of
    a grazing binary. A trapezoid fit started from a fine transit search around the coarse peak (option E in
    compare_eb_tests.py, where this one number halved planet-binary mix-ups)."""
    try:
        periods = period * (1 + np.linspace(-1e-3, 1e-3, 401))
        r = bls.power(periods, np.geomspace(0.02, min(0.5, 0.9 * periods[0]), 40), oversample=20)
        i = np.argmax(r.power)
        p0, t0, dur = r.period[i], r.transit_time[i], r.duration[i]
        half = min(max(3 * dur, 0.15), 0.45 * p0)  # fit window: the transit plus baseline either side
        near = np.abs((t - t0 + p0 / 2) % p0 - p0 / 2) < half
        lo = np.array([t0 - dur / 2, p0 * (1 - 5e-4), 0, 0.01, 0.02, -1])  # t0, period, depth, t14, fin, baseline
        hi = np.array([t0 + dur / 2, p0 * (1 + 5e-4), 1, half, 0.5, 1])
        x0 = np.clip([t0, p0, r.depth[i], 1.1 * dur, 0.2, 0], lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))
        fit = least_squares(lambda p: flat[near] - p[5] + p[2] * trapezoid(t[near], p[0], p[1], p[3], p[4]), x0,
                            bounds=(lo, hi), x_scale="jac")
        return float(fit.x[4])
    except Exception:  # a fit that fails on a junk detection costs this one feature, not the quarter
        return np.nan


def features(t, f, flat):
    """Variability features from the raw flux, transit features from the flattened flux."""
    rstd = robust_std(f)
    lo, hi = np.percentile(f, [5, 95])
    freq, power = LombScargle(t, f).autopower(minimum_frequency=1 / 30, maximum_frequency=24, samples_per_peak=5)
    i = np.argmax(power)
    fstd = robust_std(flat)

    bls = BoxLeastSquares(t, flat, dy=np.full_like(flat, fstd))  # without dy, depth errors assume sigma=1
    res = bls.power(BLS_PERIODS, BLS_DURATIONS)
    j = np.argmax(res.power)
    stats = bls.compute_stats(res.period[j], res.duration[j], res.transit_time[j])
    depth, depth_err = stats["depth"]
    return {
        # stellar variability (raw flux)
        "log_rms": np.log10(rstd + 1e-7),
        "log_amp": np.log10(hi - lo + 1e-7),
        "skew": skew(f),
        "kurtosis": kurtosis(f),
        # point-to-point scatter vs total scatter: ~1 for white noise, <<1 for slow smooth variation (spots)
        "smoothness": robust_std(np.diff(f)) / np.sqrt(2) / (rstd + 1e-9),
        "ls_log_period": np.log10(1 / freq[i]),
        "ls_power": power[i],
        # pulsation bands: delta Scuti p-modes beat faster than 5 cycles/day, gamma Doradus g-modes at 0.3-3
        "ls_power_pmode": power[freq > 5].max(),
        "ls_power_gmode": power[(freq > 0.3) & (freq < 3)].max(),
        # dips (flattened flux)
        "flat_log_rms": np.log10(fstd + 1e-7),
        "flat_skew": skew(flat),
        "frac_below_3sig": np.mean(flat < -3 * fstd),
        "frac_above_3sig": np.mean(flat > 3 * fstd),
        "bls_log_period": np.log10(res.period[j]),
        "bls_log_depth": np.log10(max(depth, 1e-7)),
        "bls_snr": depth / depth_err,
        "bls_duty_cycle": res.duration[j] / res.period[j],
        "bls_harmonic_dll": np.arcsinh(stats["harmonic_delta_log_likelihood"]),  # >0: a sine fits better than a box
        "ingress_frac": ingress_frac(bls, t, flat, res.period[j]),
        **eb_features(stats),
    }


if __name__ == "__main__":  # self-check: fake planet (equal 1% dips) vs fake binary (dips alternate 1% / 0.4%)
    import os
    import tempfile

    def fake(alt_depth, spots=0.0, v_shape=False):
        rng = np.random.default_rng(0)
        t = np.arange(0, 90, 0.0204)
        # flat-bottomed box (planet), or a triangle of the same 0.1-day width (grazing binary)
        dip = np.clip(1 - np.abs(t % 3 - 0.05) / 0.05, 0, 1) if v_shape else (t % 3) < 0.1
        depth = np.where((t // 3) % 2 == 0, 0.01, alt_depth)
        flux = 1 + 1e-4 * rng.standard_normal(t.size) - depth * dip + spots * np.sin(2 * np.pi * t / 10)
        flux[100] += 0.05  # cosmic ray
        p = os.path.join(tempfile.mkdtemp(), "fake.npz")
        np.savez(p, time=t, flux=flux, err=flux * 0 + 1e-4, quality=np.zeros(t.size, int))
        tt, ff, fl = clean(p)
        assert tt.size == t.size - 1, "cosmic ray should be the only point removed"
        assert robust_std(fl) > 5e-5, "flattened flux must keep the 1e-4 noise, even on a smooth bright rotator"
        return features(tt, ff, fl)

    planet, binary, spotted_host = fake(0.01), fake(0.004), fake(0.01, spots=0.02)
    assert abs(10 ** spotted_host["bls_log_period"] - 3) < 0.01, "transit must survive flattening of 2% spots"
    assert abs(10 ** planet["bls_log_period"] - 3) < 0.01, planet["bls_log_period"]
    assert 0.007 < 10 ** planet["bls_log_depth"] < 0.012, planet["bls_log_depth"]
    assert planet["bls_snr"] > 50, planet["bls_snr"]
    assert planet["odd_even"] < 3 and abs(planet["secondary"]) < 3, planet
    assert max(binary["odd_even"], binary["secondary"]) > 10, binary
    grazing = fake(0.01, v_shape=True)
    assert planet["ingress_frac"] < 0.25 and grazing["ingress_frac"] > 0.35, (planet["ingress_frac"], grazing["ingress_frac"])
    t = np.arange(0, 90, 0.0204)
    for nu, band, other in ((10, "pmode", "gmode"), (1.2, "gmode", "pmode")):  # delta Scuti-like, gamma Dor-like
        f = 1e-3 * np.sin(2 * np.pi * nu * t) + 1e-4 * np.random.default_rng(1).standard_normal(t.size)
        p = features(t, f, f)
        assert p[f"ls_power_{band}"] > 0.9 and p[f"ls_power_{other}"] < 0.1, (nu, p["ls_power_pmode"], p["ls_power_gmode"])
    print("ok planet", {k: round(planet[k], 2) for k in ("odd_even", "secondary", "ingress_frac")},
          "binary", {k: round(binary[k], 2) for k in ("bls_log_period", "odd_even", "secondary")},
          "grazing", {"ingress_frac": round(grazing["ingress_frac"], 2)})
