"""Build a labeled star list from public catalogs and download every Kepler quarter of every star.

Labels (all Kepler field, so every class shares the same instrument and noise):
  planet            NASA Exoplanet Archive KOI table, disposition CONFIRMED
  eclipsing_binary  Kepler Eclipsing Binary Catalog (Kirk+ 2016, J/AJ/151/68), plus planet-like binaries: KOI
                    FALSE POSITIVEs the Kepler Robovetter showed to be an eclipse of the target star itself
  delta_scuti       Murphy+ 2019 (J/MNRAS/485/2380), dSct flag
  gamma_dor         Li+ 2020 (J/MNRAS/491/3586)
  rotation          McQuillan+ 2014 (J/ApJS/211/24) spotted stars with a measured rotation period
  quiet             McQuillan+ 2014 stars with no significant periodicity
  candidate         unconfirmed KOI CANDIDATEs: never trained on, only classified at the end
"""
import collections
import http.client
import io
import lzma
import queue
import re
import shutil
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

DATA = Path(__file__).parent / "data"
LCQ = DATA / "lcq"  # compact copy the pipeline reads: time, flux, quality; one file per star and quarter
FULL = DATA / "kepler_fits"  # Kepler's original files, every column and header, xz-compressed (lossless, ~52% size)
KEEP_FREE = 10e9  # bytes: stop keeping full files when free disk space falls to this; compact copies always kept
# Two byte-identical copies of the archive, reached by different routes, so downloading from both at once adds up
S3 = "https://stpubdata.s3.amazonaws.com"  # STScI's public copy of the Kepler archive, on Amazon (Virginia)
MIRROR = "https://exoplanetarchive.ipac.caltech.edu"  # NASA Exoplanet Archive's copy (Caltech), behind Cloudflare
THREADS = {S3: 64, MIRROR: 16}  # connections per source: each to Amazon is slow (260 ms away), so it needs many
PER_CLASS = 3000  # every catalog star for the four smaller classes; rotation (25k) and quiet (99k) trimmed to this
N_CANDIDATES = 40
# Long-cadence file timestamp -> quarter. Q4 has two: stars on the CCD module that died mid-quarter got an early file.
# Q0 (2009131105131) is left out: a 10-day commissioning run cannot hold four transits.
TIMESTAMPS = {"2009166043257": 1, "2009259160929": 2, "2009350155506": 3, "2010078095331": 4, "2010009091648": 4,
              "2010174085026": 5, "2010265121752": 6, "2010355172524": 7, "2011073133259": 8, "2011177032512": 9,
              "2011271113734": 10, "2012004120508": 11, "2012088054726": 12, "2012179063303": 13,
              "2012277125453": 14, "2013011073258": 15, "2013098041711": 16, "2013131215648": 17}
# Download order: the first version's quarters first, then the rest, so every star gains a quarter at a time and
# a run stopped early still leaves a usable dataset.
ORDER = [9, 10, 8, 5, 1, 2, 3, 4, 6, 7, 11, 12, 13, 14, 15, 16, 17]


def get(url, timeout=180):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def vizier(table, cols):
    cache = DATA / "catalogs" / ("_".join([table.replace("/", "_")] + cols) + ".csv")
    if cache.exists():  # these queries take minutes and the network is flaky: fetch each catalog once
        return pd.read_csv(cache)
    q = urllib.parse.urlencode({"-source": table, "-out": ",".join(cols), "-out.max": "unlimited"})
    lines = [l for l in get(f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?{q}", 900).decode().splitlines()
             if l and not l.startswith("#")]
    # asu-tsv: header line, units line, dashes line, then rows
    df = pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[3:])), sep="\t", skipinitialspace=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def build_labels():
    q = ("select kepid,kepoi_name,kepler_name,koi_disposition,koi_period,koi_depth,koi_duration,koi_model_snr,"
         "koi_fpflag_nt,koi_fpflag_ss,koi_fpflag_co,koi_fpflag_ec "
         "from cumulative")
    koi = pd.read_csv(io.BytesIO(get("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?format=csv&query="
                                     + urllib.parse.quote(q))))
    koi.to_csv(DATA / "koi.csv", index=False)
    # Cuts keep signals visible in a single ~90-day quarter: >=4 transits/eclipses, strong transits, clear spots.
    strong = "0.5 < koi_period < 20 and koi_model_snr > 40"
    sets = {
        "planet": koi.query(f"koi_disposition == 'CONFIRMED' and {strong}").kepid,
        "eclipsing_binary": pd.concat([
            vizier("J/AJ/151/68/catalog", ["KIC", "Per"]).query("0.3 < Per < 20").KIC,
            # stellar-eclipse flag without a centroid offset: the binary is the target itself. With an offset it is a
            # neighbour's light leaking in, which a light curve alone cannot tell from a planet: label noise, left out.
            koi.query(f"koi_disposition == 'FALSE POSITIVE' and koi_fpflag_ss == 1 and koi_fpflag_co == 0 and {strong}").kepid,
        ]),
        "delta_scuti": vizier("J/MNRAS/485/2380/table1", ["KIC", "dSct"]).query("dSct == 1").KIC,
        "gamma_dor": vizier("J/MNRAS/491/3586/table1", ["KIC"]).KIC,
        "rotation": vizier("J/ApJS/211/24/table1", ["KIC", "Prot", "Rper"]).query("Rper > 2000 and Prot < 30").KIC,
        "quiet": vizier("J/ApJS/211/24/table2", ["KIC"]).KIC,
    }
    lab = pd.concat([pd.DataFrame({"kic": s.astype(int).unique(), "label": k}) for k, s in sets.items()])
    # A star in two catalogs (e.g. a planet host that is also an EB) has an ambiguous label: drop it.
    # Any KOI host is also kept out of the variable/quiet classes, since it may hide a transit.
    lab = lab[~lab.kic.duplicated(keep=False)]
    lab = lab[~(lab.label.isin(["delta_scuti", "gamma_dor", "rotation", "quiet"]) & lab.kic.isin(koi.kepid))]
    lab = pd.concat([g.sample(min(len(g), PER_CLASS), random_state=0) for _, g in lab.groupby("label")])
    cand = koi.query(f"koi_disposition == 'CANDIDATE' and {strong}").kepid.drop_duplicates()
    cand = cand[~cand.isin(lab.kic)].sample(N_CANDIDATES, random_state=0)
    lab = pd.concat([lab, pd.DataFrame({"kic": cand.values, "label": "candidate"})], ignore_index=True)
    lab.to_csv(DATA / "labels.csv", index=False)
    return lab


def list_quarters(kic):
    """Timestamps of every long-cadence file the archive holds for a star (None if the listing failed)."""
    k = f"{kic:09d}"
    for _ in range(3):
        try:
            xml = get(f"{S3}/?list-type=2&prefix=kepler/public/lightcurves/{k[:4]}/{k}/", timeout=60).decode()
            return [ts for ts in re.findall(r"kplr\d{9}-(\d{13})_llc\.fits", xml) if ts in TIMESTAMPS]
        except Exception:
            pass
    return None


def s3_path(kic, ts):
    k = f"{kic:09d}"
    return f"/kepler/public/lightcurves/{k[:4]}/{k}/kplr{k}-{ts}_llc.fits"


def mirror_paths(wanted):
    """(kic, ts) -> path of that file on the Caltech mirror. Its folders don't follow from the KIC number, so read
    them from the archive's bulk-download scripts (38 MB, every quarter). Empty if the mirror can't be reached."""
    tgz = DATA / "catalogs" / "Kepler_Quarterly_wget.tar.gz"
    for _ in range(0 if tgz.exists() else 3):  # fetched once, like the catalogs
        try:
            tgz.with_suffix(".part").write_bytes(Conn(MIRROR).get(f"/bulk_data_download/{tgz.name}"))
            tgz.with_suffix(".part").rename(tgz)
            break
        except Exception:
            pass
    if not tgz.exists():
        return {}
    pat = re.compile(rb"ETSS//Kepler/\d{3}/\d{3}/\d{2}/kplr(\d{9})-(\d{13})_llc\.fits")
    paths = {}
    with tarfile.open(tgz, mode="r:gz") as tar:
        for member in tar:
            for m in pat.finditer(tar.extractfile(member).read()):
                if (key := (int(m[1]), m[2].decode())) in wanted:
                    paths[key] = "/data/" + m[0].decode()
    return paths


def quarter_files(kic, ts):
    """Where one quarter is kept: the compact copy, the full original, and whether the full one is still wanted."""
    k = f"{kic:09d}"
    full = FULL / k[:4] / k / f"kplr{k}-{ts}_llc.fits.xz"  # same folder layout as the archive
    return LCQ / f"{kic}_{ts}.npz", full, not full.exists() and shutil.disk_usage(DATA).free > KEEP_FREE


def download_quarter(task):
    """One quarter from Amazon (predict.py's path); True if its compact copy is on disk afterwards."""
    kic, ts = task
    out, _, want_full = quarter_files(kic, ts)
    if out.exists() and not want_full:
        return True
    for _ in range(3):  # the network here is flaky: retry, then leave the file for the next run
        try:
            raw = get(S3 + s3_path(kic, ts), timeout=120)
        except Exception:
            continue
        if raw.startswith(b"SIMPLE"):
            store_quarter(kic, ts, raw)
            break
    return out.exists()


def store_quarter(kic, ts, raw):
    """Keep one downloaded FITS file: the full original if still wanted, the compact copy if missing."""
    out, full, want_full = quarter_files(kic, ts)
    if want_full:  # write then rename, so a killed run never leaves a half file
        full.parent.mkdir(parents=True, exist_ok=True)
        part = full.with_name(full.name + ".part")
        part.write_bytes(lzma.compress(raw, preset=6))
        part.rename(full)
    if not out.exists():
        with fits.open(io.BytesIO(raw)) as h:
            d, quarter = h[1].data, h[0].header["QUARTER"]
            tmp = out.with_suffix(".part.npz")
            # float32 time is still good to ~3 s; flux and quality are stored exactly. 27 KB instead of 500 KB.
            np.savez_compressed(tmp, time=d["TIME"].astype("f4"), flux=d["PDCSAP_FLUX"].astype("f4"),
                                quality=d["SAP_QUALITY"], quarter=quarter)
        tmp.rename(out)


class Conn:
    """A kept-alive HTTPS connection: the TCP and TLS handshakes (0.5 s to Amazon) are paid once, not per file."""

    def __init__(self, base):
        self.host, self.c = urllib.parse.urlsplit(base).hostname, None

    def get(self, path, min_speed=10e3):
        start = time.monotonic()
        try:
            if self.c is None:
                self.c = http.client.HTTPSConnection(self.host, timeout=10)  # 10 s without a byte: stalled
            self.c.request("GET", path, headers={"User-Agent": "kepler-lightcurve-download/1.0"})
            r = self.c.getresponse()
            body = bytearray()
            while chunk := r.read1(1 << 16):
                body += chunk
                # About 1 transfer in 10 crawls at a few KB/s, and a fresh connection usually won't. Judged by speed,
                # not time: on a saturated link every file is slow, and cutting those wastes what they already got.
                if (dt := time.monotonic() - start) > 15 and len(body) < min_speed * dt:
                    raise TimeoutError(path)
            size = r.headers.get("Content-Length")
            if r.status != 200 or (size and int(size) != len(body)):
                raise OSError(f"HTTP {r.status}, {len(body)} bytes: {path}")
            return bytes(body)
        except Exception:
            if self.c is not None:
                self.c.close()
            self.c = None
            raise


def worker(src, path_of, tasks, stats, lock):
    conn, bad = Conn(src), 0
    while bad < 10:  # a source that keeps failing (outage, rate limit) bows out and the other finishes the work
        try:
            kic, ts, rounds = tasks.get_nowait()
        except queue.Empty:
            return
        out, _, want_full = quarter_files(kic, ts)
        if out.exists() and not want_full:
            continue
        stats["quarter"] = TIMESTAMPS[ts]
        for attempt in range(3):  # each retry opens a fresh connection
            try:
                raw = conn.get(path_of(kic, ts))
                if raw.startswith(b"SIMPLE") and len(raw) % 2880 == 0:  # FITS files are whole 2880-byte blocks
                    break
                raise ValueError("not a FITS file")  # e.g. an error page served with status 200
            except Exception:
                with lock:
                    stats["retries"] += 1
                time.sleep(2 * attempt)
        else:
            bad += 1
            if rounds < 2:
                tasks.put((kic, ts, rounds + 1))  # back of the queue, where the other source may take it
            continue
        bad = 0
        store_quarter(kic, ts, raw)
        with lock:
            stats[src, "files"] += 1
            stats[src, "bytes"] += len(raw)


def download_all(todo):
    """Fetch (kic, ts) files from both copies at once. All workers share one queue, so the faster source simply
    takes more files. Prints the speed of each source every minute."""
    tasks = queue.Queue()
    for kic, ts in todo:
        tasks.put((kic, ts, 0))
    mirror = mirror_paths(set(todo))
    print(f"{len(mirror)} of {len(todo)} files are on the Caltech mirror too", flush=True)
    # shortcut: a file missing from the mirror fails there (KeyError) and is requeued for Amazon; fine while the
    # mirror has every file (all 168,620 on 10 Dec 2026), worth a real fallback if that ever changes
    path_of = {S3: s3_path, MIRROR: lambda kic, ts: mirror[kic, ts]}
    stats, lock = collections.Counter(), threading.Lock()
    threads = [threading.Thread(target=worker, args=(src, path_of[src], tasks, stats, lock), name=src, daemon=True)
               for src, n in THREADS.items() if src == S3 or mirror for _ in range(n)]
    for t in threads:
        t.start()
    last, tic = collections.Counter(), time.monotonic()
    while any(t.is_alive() for t in threads):
        time.sleep(5)
        if time.monotonic() - tic < 60:
            continue
        with lock:
            now = stats.copy()
        dt, tic = time.monotonic() - tic, time.monotonic()
        speed = " | ".join(f"{name} ({sum(t.is_alive() and t.name == src for t in threads)} conns) "
                           f"{(now[src, 'files'] - last[src, 'files']) / dt:.1f} files/s, "
                           f"{(now[src, 'bytes'] - last[src, 'bytes']) / dt / 1e6:.2f} MB/s"
                           for name, src in (("Amazon", S3), ("Caltech", MIRROR)))
        print(f"{time.strftime('%H:%M')} (quarter {now['quarter']}) {tasks.qsize()} queued | {speed} | "
              f"{now['retries'] - last['retries']} retries | {shutil.disk_usage(DATA).free / 1e9:.1f} GB free",
              flush=True)
        last = now


if __name__ == "__main__":
    LCQ.mkdir(parents=True, exist_ok=True)
    lab = pd.read_csv(DATA / "labels.csv") if (DATA / "labels.csv").exists() else build_labels()
    print(lab.label.value_counts().to_string(), flush=True)
    path = DATA / "manifest.csv"  # which quarters exist for each star; stars whose listing failed are retried
    man = pd.read_csv(path, dtype={"ts": str}) if path.exists() else pd.DataFrame({"kic": [], "ts": []})
    todo = lab.kic[~lab.kic.isin(man.kic)].tolist()
    with ThreadPoolExecutor(32) as pool:
        found = [(k, ts) for k, tss in zip(todo, pool.map(list_quarters, todo)) if tss for ts in tss]
    man = pd.concat([man, pd.DataFrame(found, columns=["kic", "ts"])], ignore_index=True).astype({"kic": int})
    man.to_csv(path, index=False)
    rank = {q: i for i, q in enumerate(ORDER)}
    man = man.assign(order=man.ts.map(TIMESTAMPS).map(rank)).sort_values(["order", "kic"])
    print(f"{len(man)} quarter files for {man.kic.nunique()} of {len(lab)} stars", flush=True)
    download_all([(int(k), ts) for k, ts in zip(man.kic, man.ts)])
    print("missing:", sum(not (LCQ / f"{k}_{ts}.npz").exists() for k, ts in zip(man.kic, man.ts)),
          "| full files kept:", sum(1 for _ in FULL.rglob("*.fits.xz")), "of", len(man))
