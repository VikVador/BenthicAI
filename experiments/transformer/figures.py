r"""Importance of the inputs for the transformer: loss of test R^2 when a feature (or a variable) is hidden.

Reads <results>/transformer/importance.csv (experiments/transformer/train.py) and draws two heatmaps, traits
against variables (the 3 statistics of a variable hidden together) and traits against features (traits without skill left out), in
<results>/transformer/importance_variables.png and importance_features.png.

Usage (environment neptune):
    python experiments/transformer/figures.py --results experiments/diagnostics/results_k10
"""

import argparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pathlib import Path

# isort: split
from experiments.diagnostics.figures import NAMES

VARIABLES = {
    "votemper": "Temperature", "dox": "Oxygen", "poc": "POC", "par": "Light", "fCSED": "fCSED", "sCSED": "sCSED",
    "botfluxPOC": "POC flux", "botstress": "Bottom stress", "hypoxia_days_log1p": "Hypoxia days",
}
STATS = {"mean": r"$\mu$", "std": r"$\sigma$", "min": r"$\min$"}


def heatmap(table: pd.DataFrame, columns: list, labels: list, path: Path, width: float):
    r"""Heatmap of the loss of R^2, traits in rows."""
    values = table[columns].values
    vmax = np.nanquantile(np.abs(values), 0.98)
    fig, ax = plt.subplots(figsize=(width, 4.0))
    image = ax.imshow(values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(columns)), labels, rotation=90 if len(columns) > 12 else 30, ha="center" if len(columns) > 12 else "right", fontsize=8.5)
    ax.set_yticks(range(len(table)), [NAMES.get(t, t) for t in table.index], fontsize=8.5)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(image, ax=ax, extend="both", fraction=0.04, pad=0.02)
    bar.set_label(r"Loss of $R^2$ when hidden [$-$]", fontsize=9.5)
    bar.ax.tick_params(labelsize=8.5)
    fig.savefig(path, dpi=256, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Importance heatmaps of the transformer.")
    parser.add_argument("--results", type=str, required=True)
    args = parser.parse_args()
    out = Path(args.results) / "transformer"

    importance = pd.read_csv(out / "importance.csv").pivot(index="trait", columns="hidden", values="r2")
    loss = importance.drop(columns="none").rsub(importance["none"], axis=0)
    # A trait without skill (R^2 < 0 with all the inputs) has no meaningful importance: left out
    skilled = importance["none"][importance["none"] > 0].sort_values(ascending=False)
    print("left out (R^2 < 0):", [t for t in importance.index if t not in skilled.index])
    loss = loss.loc[skilled.index]

    variables = list(VARIABLES)
    order = loss[variables].mean().sort_values(ascending=False).index.tolist()
    heatmap(loss, order, [VARIABLES[v] for v in order], out / "importance_variables.png", 9.8)

    features = [c for c in loss.columns if c not in VARIABLES or c == "hypoxia_days_log1p"]
    features = sorted(features, key=lambda f: (order.index(f.rsplit("_", 1)[0]) if f.rsplit("_", 1)[0] in order else order.index(f), f))
    labels = [VARIABLES["hypoxia_days_log1p"] if f == "hypoxia_days_log1p" else f"{VARIABLES[f.rsplit('_', 1)[0]]}, {STATS[f.rsplit('_', 1)[1]]}" for f in features]
    heatmap(loss, features, labels, out / "importance_features.png", 9.8)
    print(loss[order].round(3))
