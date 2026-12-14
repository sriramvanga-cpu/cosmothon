"""Build a quiet/rotation label variant from the Santos+ 2019/2021 catalogs.

Why: McQuillan+ 2014's "quiet" sample includes stars the more sensitive Santos+
catalogs find rotating, and vice versa. The README already measures this boundary;
this script turns it into a trainable label variant and a disputed-star list.

Rules (conservative):
  quiet  -> rotation  if either Santos+ catalog detects a period < 30 d
  rotation -> quiet   only if BOTH Santos+ catalogs list it as a non-detection and
                       neither lists a rotation period
  everything else unchanged

Outputs:
  data/labels_consensus.csv   kic,label
  data/labels_disputed.csv    kic,original,consensus,status
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
CAT = DATA / "catalogs"


def kics(path, period_col=None, max_period=None):
    d = pd.read_csv(path)
    if period_col and max_period is not None:
        d = d[d[period_col] < max_period]
    return set(d.KIC.astype(int))


def main():
    labels = pd.read_csv(DATA / "labels.csv").drop_duplicates("kic")
    s19_rot = kics(CAT / "J_ApJS_244_21_table3_KIC_Prot_Sph.csv", "Prot", 30)
    s19_quiet = kics(CAT / "J_ApJS_244_21_table4_KIC.csv")
    s21_rot = kics(CAT / "J_ApJS_255_17_table1_KIC_Prot_Sph.csv", "Prot", 30)
    s21_quiet = kics(CAT / "J_ApJS_255_17_table2_KIC.csv")

    out, disputed = [], []
    for row in labels.itertuples():
        label, kic = row.label, int(row.kic)
        status = "not_covered"
        if label == "quiet":
            if kic in s19_rot or kic in s21_rot:
                label, status = "rotation", "conflict_quiet_to_rotation"
            elif kic in s19_quiet or kic in s21_quiet:
                status = "agree_quiet"
            else:
                status = "unknown_quiet"
        elif label == "rotation":
            if kic in s19_rot or kic in s21_rot:
                status = "agree_rotation"
            elif kic in s19_quiet and kic in s21_quiet:
                label, status = "quiet", "conflict_rotation_to_quiet"
            else:
                status = "unknown_rotation"
        out.append({"kic": kic, "label": label})
        if label in ("quiet", "rotation") or status.startswith(("conflict", "unknown")):
            disputed.append({"kic": kic, "original": row.label, "consensus": label, "status": status})

    cons = pd.DataFrame(out)
    cons.to_csv(DATA / "labels_consensus.csv", index=False)
    pd.DataFrame(disputed).to_csv(DATA / "labels_disputed.csv", index=False)
    print("changed:")
    print(pd.DataFrame(disputed).query("original != consensus").status.value_counts().to_string())
    print("\nconsensus counts:")
    print(cons.label.value_counts().to_string())
    print("\nquiet/rotation status on the original sample:")
    print(pd.DataFrame(disputed).query("original in ['quiet', 'rotation']").status.value_counts().to_string())


if __name__ == "__main__":
    main()
