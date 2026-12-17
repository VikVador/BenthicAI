r"""Figures of the paper: maps of the present and of the four futures of the final GP.

One block per variable (benthic/plots.py): the present as a large map, with the stations, and a 2 x 2 grid of the
futures, rows the scenarios (SSP1-2.6, SSP5-8.5), columns the periods (2040-2050, 2090-2100); one colorbar.
Colour scale: the 2nd and 98th percentiles of the present map, shared by the futures, which saturate out of it.

Figures (PDF and PNG at 300 dpi, in <results>/figures/Paper-V2), <name>_<kind>:
    - name: map_<variable>, one block per variable of VARIABLES, and stack_posegrp (the 3 posegrp) and stack_indices
            (biodeposition, biomixing, bioirrigation), one block under the other,
    - kind: mean (viridis), or sd (magma), the relative uncertainty 100 SD / mean [%], masked where the mean is
            below MIN_PRESENT.

Usage, from the root of the repository:
    python experiments/paper/figures.py --results experiments/diagnostics/results
"""

import argparse
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.colors import Normalize
from pathlib import Path

# isort: split
from benthic.data.traits import NAMES, UNIT_ABUNDANCE
from benthic.plots import BLOCK, PERIODS, PRESENT, WIDTH, Maps, bold, relative_sd, save, style

VARIABLES = ["posegrp1", "posegrp2", "posegrp3", "de", "mi", "ir", "dep", "total_abundance"]
FIGURES = {
    **{f"map_{v}": [v] for v in VARIABLES},
    "stack_posegrp": ["posegrp1", "posegrp2", "posegrp3"],
    "stack_indices": ["de", "mi", "ir"],
}
CMAPS = {"mean": "viridis", "sd": "magma"}
UNITS = {"total_abundance": UNIT_ABUNDANCE}  # [-] when not given


class Paper(Maps):
    def values(self, variable: str, kind: str) -> dict:
        r"""{period: field} of a variable: its mean, or its relative SD [%]."""
        means = {p: self.field(p, f"{variable}_mean") for p in PERIODS}
        if kind == "mean":
            return means
        return {p: relative_sd(self.field(p, f"{variable}_sd"), means[p]) for p in PERIODS}

    def label(self, variable: str, kind: str) -> str:
        if kind == "sd":
            return rf"{bold(NAMES[variable])}, relative SD [$\%$]"
        return rf"{bold(NAMES[variable])} {UNITS.get(variable, r'[$-$]')}"

    def figure(self, variables: list, kind: str, path: Path):
        r"""The blocks of the variables, one under the other."""
        fig = plt.figure(figsize=(WIDTH, BLOCK * len(variables)))
        outer = fig.add_gridspec(len(variables), 1, hspace=0.08, wspace=0.22)
        for r, variable in enumerate(variables):
            fields = self.values(variable, kind)
            norm = Normalize(*np.nanquantile(fields[PRESENT], [0.02, 0.98]))
            self.block(
                fig,
                outer[r, 0],
                fields,
                plt.get_cmap(CMAPS[kind]),
                norm,
                self.label(variable, kind),
                name=variable,
                top=r == 0,
                bottom=r == len(variables) - 1,
            )
        save(fig, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Figures of the paper.")
    parser.add_argument("--results", type=str, default="experiments/diagnostics/results")
    parser.add_argument(
        "--only", type=str, nargs="+", default=None, help="Subset of the figures (map_mi, ...)."
    )
    args = parser.parse_args()

    style(constrained=False)
    paper = Paper(Path(args.results))
    out = paper.out / "Paper-V2"
    out.mkdir(parents=True, exist_ok=True)
    for name, variables in FIGURES.items():
        if args.only is None or name in args.only:
            for kind in CMAPS:
                paper.figure(variables, kind, out / f"{name}_{kind}")
    print(f"Figures in {out}")
