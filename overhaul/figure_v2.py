"""Draw the v2 held-out confusion matrix."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "report"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 9, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 150, "savefig.bbox": "tight"})


def main():
    m = json.loads((OUT / "metrics.json").read_text())
    labels = m["confusion"]["labels"]
    cm = np.asarray(m["confusion"]["matrix"])
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    frac = np.divide(cm, cm.sum(1, keepdims=True), out=np.zeros_like(cm, dtype=float),
                     where=cm.sum(1, keepdims=True) != 0)
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if frac[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true (catalog)")
    ax.set_title("v2 held-out stars: counts (shade = row fraction)", loc="left")
    fig.savefig(OUT / "confusion_v2.png")
    print("wrote", OUT / "confusion_v2.png")


if __name__ == "__main__":
    main()
