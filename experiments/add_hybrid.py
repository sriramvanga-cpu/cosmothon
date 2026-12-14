"""Add the 131 stars labeled by BOTH the delta Scuti and gamma Dor catalogs as a `hybrid` class.

These stars are currently dropped by fetch_data.build_labels (duplicate labels). A
7-class variant can keep them. This script writes the label file, lists their Kepler
quarters, and downloads the compact light curves (no full FITS, to respect disk space).

Run: .venv/bin/python experiments/add_hybrid.py
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
import fetch_data as FD  # noqa: E402

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
CAT = DATA / "catalogs"


def main():
    labels = pd.read_csv(DATA / "labels.csv").drop_duplicates("kic")
    dsct = set(pd.read_csv(CAT / "J_MNRAS_485_2380_table1_KIC_dSct.csv").query("dSct == 1").KIC.astype(int))
    gdor = set(pd.read_csv(CAT / "J_MNRAS_491_3586_table1_KIC.csv").KIC.astype(int))
    koi = set(pd.read_csv(DATA / "koi.csv").kepid.astype(int))
    hybrid = sorted((dsct & gdor) - koi - set(labels.kic))
    print(f"{len(hybrid)} hybrid stars to add (dropping KOI hosts and any already labeled)")

    out = pd.concat([labels[["kic", "label"]], pd.DataFrame({"kic": hybrid, "label": "hybrid"})], ignore_index=True)
    out.to_csv(DATA / "labels_hybrid.csv", index=False)
    print(out.label.value_counts().to_string())

    path = DATA / "manifest_hybrid.csv"
    man = pd.read_csv(path, dtype={"ts": str}) if path.exists() else pd.DataFrame({"kic": [], "ts": []})
    todo = [k for k in hybrid if k not in set(man.kic)]
    with ThreadPoolExecutor(32) as pool:
        found = [(k, ts) for k, tss in zip(todo, pool.map(FD.list_quarters, todo)) if tss for ts in tss]
    man = pd.concat([man, pd.DataFrame(found, columns=["kic", "ts"])], ignore_index=True).astype({"kic": int})
    man.to_csv(path, index=False)
    print(f"{len(man)} quarter files for {man.kic.nunique()} hybrid stars")

    FD.KEEP_FREE = 20e9  # compact copies are enough; do not fill the remaining disk with full FITS
    FD.download_all([(int(k), ts) for k, ts in zip(man.kic, man.ts)])
    missing = sum(not (FD.LCQ / f"{k}_{ts}.npz").exists() for k, ts in zip(man.kic, man.ts))
    print(f"missing compact files: {missing} of {len(man)}")


if __name__ == "__main__":
    main()
