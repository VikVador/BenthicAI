r"""Script to draw, for every trait, the mean predicted values of the present and of the four futures (HR-run model).

One figure per trait (the four indices de, mi, ir, dep together, and total abundance apart), written in --out:
    rows    = present (ECE_hist 2008-2018), SSP1-2.6 2040-2050, SSP5-8.5 2040-2050, SSP1-2.6 2090-2100, SSP5-8.5 2090-2100,
    columns = the modalities of the trait.
Values are the posterior means of the maps of run_map_hr.py (effect traits as shares of the community). Every column
has a single colour scale shared by its five rows, so the periods can be compared directly. The sampled stations
are marked as white dots; --hatch_mess cross-hatches the cells with MESS < 0.

Run from the root of the repository:
    python experiments/plot_mean_values.py --maps final_maps --tag final --out maps_mean_values
"""

import argparse
import matplotlib
import numpy as np
import sys
import torch
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
# isort: split
from benthic.config import PATH_DATASET_COORDINATES
from benthic.diagnostics.plot_debug import plot_stations
from run_gp_classifier import TRAIT_OUTPUTS

ROWS = [("ECE_hist", "Present (2008-2018)"), ("ECE_ssp126_2040-2050", "SSP1-2.6, 2040-2050"),
        ("ECE_ssp585_2040-2050", "SSP5-8.5, 2040-2050"), ("ECE_ssp126_2090-2100", "SSP1-2.6, 2090-2100"),
        ("ECE_ssp585_2090-2100", "SSP5-8.5, 2090-2100")]
INDICES = {"ir": "Bioirrigation (ir)", "mi": "Biomixing (mi)", "de": "Biodeposition (de)", "dep": "Deposit feeding (dep)"}


POSEGRP = {"posegrp1": "Episodic (1)", "posegrp2": "Opportunist (2)", "posegrp3": "Precocial (3)"}


def label(output: str, trait: str) -> str:
    if output in POSEGRP:
        return POSEGRP[output]
    rest = output[len(trait):].strip("_").replace("_share", "")
    return rest.replace("_", " ") or output


def figures(ds: xr.Dataset) -> dict:
    r"""Figure name -> list of (variable, column title)."""
    figs = {}
    for trait, outputs in TRAIT_OUTPUTS.items():
        if trait in INDICES:
            continue
        names = [f"{o}_share" if f"{o}_share" in ds else o for o in outputs]
        figs[trait] = [(n, label(n, trait)) for n in names]
    figs["indices"] = list(INDICES.items())
    figs["total_abundance"] = [("total_abundance", "Total abundance")]
    return figs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mean values of the present and the four futures, one figure per trait.")
    parser.add_argument("--maps", default="final_maps", help="Folder with HR_<run>_<tag>.nc.")
    parser.add_argument("--tag", default="final", help="Tag of the maps.")
    parser.add_argument("--out", default="maps_mean_values", help="Output folder.")
    parser.add_argument("--hatch_mess", action="store_true", help="Cross-hatch the cells with MESS < 0.")
    parser.add_argument("--dpi", type=int, default=110)
    args = parser.parse_args()

    maps = [xr.open_dataset(Path(args.maps) / f"HR_{run}_{args.tag}.nc") for run, _ in ROWS]
    lat, lon = maps[0].lat.values, maps[0].lon.values
    coords = torch.load(PATH_DATASET_COORDINATES, weights_only=True).numpy()
    outline = np.isfinite(maps[0]["total_abundance"].values).astype(float)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for fig_name, panels in figures(maps[0]).items():
        ncol = len(panels)
        fig, axes = plt.subplots(len(ROWS), ncol, figsize=(2.9 * ncol + 0.8, 2.75 * len(ROWS) + 0.9), squeeze=False)
        for j, (var, title) in enumerate(panels):
            values = [np.ma.masked_invalid(m[var].values) for m in maps]
            vmin = min(float(v.min()) for v in values)
            vmax = max(float(v.max()) for v in values)
            for i, (m, v) in enumerate(zip(maps, values)):
                ax = axes[i, j]
                pc = ax.pcolormesh(lon, lat, v, cmap="viridis", vmin=vmin, vmax=vmax, shading="auto")
                if args.hatch_mess:
                    novel = (m["mess"].values < 0).astype(float)
                    ax.contourf(lon, lat, np.where(np.isfinite(m["mess"].values), novel, np.nan), levels=[0.5, 1.5],
                                colors="none", hatches=["xxxx"])
                ax.contour(lon, lat, outline, levels=[0.5], colors="k", linewidths=0.6)
                plot_stations(ax, coords, size=3)
                ax.set_xlim(26.9, 32)
                ax.set_ylim(42, 46.9)
                ax.tick_params(labelsize=6)
                if i == 0:
                    ax.set_title(title, fontsize=10)
                if j == 0:
                    ax.set_ylabel(ROWS[i][1], fontsize=9)
            cbar = fig.colorbar(pc, ax=axes[:, j], orientation="horizontal", fraction=0.025, pad=0.03, aspect=25)
            cbar.ax.tick_params(labelsize=7)
            if var.endswith("_share") or fig_name not in ("indices", "total_abundance"):
                cbar.set_label("share of the community", fontsize=8)
        name = fig_name.replace("_", " ")
        fig.suptitle(f"{name}: mean predicted value (one colour scale per column)"
                     + (", cross-hatched = MESS < 0" if args.hatch_mess else ""), fontsize=12,
                     y=axes[0, 0].get_position().y1 + 0.035)
        fig.savefig(out / f"{fig_name}.png", dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"Written {out / f'{fig_name}.png'}", flush=True)
