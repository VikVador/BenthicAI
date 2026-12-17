r"""Where the maps extrapolate: the cells whose inputs lie out of the range seen in training.

For every mean input of the final GP (the input_<feature>_mean of its maps), a cell is out of distribution when its
value is below the minimum or above the maximum over the training stations. Outputs (in
<results>/figures/Out-of-Distribution), not for the paper:
    - input_<feature>.pdf:  the input over the present and the four futures, out-of-distribution cells outlined in red,
    - ood_count.pdf:        the number of mean inputs out of distribution in every cell,
    - ood_fraction.csv:     the share of the cells of the map out of distribution, per input and period.

Usage, from the root of the repository:
    python experiments/paper/ood.py --results experiments/diagnostics/results
"""

import argparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.colors import BoundaryNorm, Normalize
from pathlib import Path

# isort: split
from benthic.data.climate import RUN_NAMES
from benthic.data.dataset import load_stations
from benthic.plots import BLOCK, PC, PERIODS, PRESENT, WIDTH, Maps, bold, save, style

OOD = "#d62728"


class Inputs(Maps):
    r"""Maps of the mean inputs of the final GP, with the cells out of the training range outlined."""

    def __init__(self, results: Path):
        super().__init__(results)
        names = self.maps[PRESENT].data_vars
        self.features = [
            v.removeprefix("input_")
            for v in names
            if v.startswith("input_") and v.endswith("_mean")
        ]
        X = load_stations(self.features)["X"]
        self.range = {f: (X[:, j].min(), X[:, j].max()) for j, f in enumerate(self.features)}

    def ood(self, period: str, feature: str) -> np.ndarray:
        r"""1 where the input is out of the training range, 0 inside, NaN off the map."""
        x = self.field(period, f"input_{feature}")
        low, high = self.range[feature]
        return np.where(np.isfinite(x), ((x < low) | (x > high)).astype(float), np.nan)

    def overlay(self, ax, period: str, name: str):
        if name in self.range:
            mask = np.nan_to_num(self.ood(period, name))
            if mask.any():
                ax.contour(
                    self.lon,
                    self.lat,
                    mask,
                    levels=[0.5],
                    colors=OOD,
                    linewidths=0.7,
                    transform=PC,
                    zorder=4,
                )

    def single(self, feature: str, path: Path):
        r"""One input over the five periods, its colour scale the 2nd and 98th percentiles of the present."""
        fields = {p: self.field(p, f"input_{feature}") for p in PERIODS}
        name, unit = RUN_NAMES[feature.removesuffix("_mean")]
        norm = Normalize(*np.nanquantile(fields[PRESENT], [0.02, 0.98]))
        fig = plt.figure(figsize=(WIDTH, BLOCK))
        spec = fig.add_gridspec(1, 1)[0, 0]
        self.block(
            fig, spec, fields, plt.get_cmap("viridis"), norm, f"{bold(name)} {unit}", feature
        )
        save(fig, path)

    def count(self, path: Path):
        r"""Number of mean inputs out of distribution in every cell, for the five periods."""
        n = len(self.features)
        fields = {p: sum(self.ood(p, f) for f in self.features) for p in PERIODS}
        cmap = plt.get_cmap("viridis", n + 1)
        norm = BoundaryNorm(np.arange(n + 2) - 0.5, cmap.N)
        label = r"Inputs out of the training range [$-$]"
        fig = plt.figure(figsize=(WIDTH, BLOCK))
        spec = fig.add_gridspec(1, 1)[0, 0]
        self.block(
            fig, spec, fields, cmap, norm, label, extend="neither", ticks=range(n + 1), labelpad=12
        )
        save(fig, path)

    def fractions(self) -> pd.DataFrame:
        r"""Share of the cells of every map out of distribution, below and above the training range."""
        rows = []
        for f, (low, high) in self.range.items():
            for p in PERIODS:
                x = self.field(p, f"input_{f}")
                x = x[np.isfinite(x)]
                rows.append({
                    "input": f,
                    "period": p,
                    "low": low,
                    "high": high,
                    "ood_fraction": np.mean((x < low) | (x > high)),
                    "below": np.mean(x < low),
                    "above": np.mean(x > high),
                })
        return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cells of the maps out of the training range of the inputs."
    )
    parser.add_argument("--results", type=str, default="experiments/diagnostics/results")
    args = parser.parse_args()

    style(constrained=False)
    inputs = Inputs(Path(args.results))
    out = inputs.out / "Out-of-Distribution"
    out.mkdir(parents=True, exist_ok=True)
    for feature in inputs.features:
        inputs.single(feature, out / f"input_{feature}")
    inputs.count(out / "ood_count")
    table = inputs.fractions()
    table.to_csv(out / "ood_fraction.csv", index=False)
    print(table.pivot(index="input", columns="period", values="ood_fraction").round(3).to_string())
    print(f"Figures in {out}")
