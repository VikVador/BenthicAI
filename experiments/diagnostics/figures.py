r"""Figures of the maps of the final GP (experiments/training/train.py, job final).

Figures, in <results>/figures:
    - stations.png:                    the stations on the Black Sea, the cells of the model shaded,
    - evolution_<variable>.png:        a variable today and in the four futures (one colour scale), and its relative
                                       change (one scale centred on 0), for the total abundance, posegrp1-3 and the 4 indices,
    - appendix_<period>_indices.png:   the 4 indices and the total abundance (one colour scale per panel), with
                                       their relative change for a future,
    - appendix_<period>_indices_sd.png:    their standard deviation,
    - appendix_<period>_<i>.png:       two composition traits, one row per trait (one scale per modality): the
                                       shares today, the relative change of the shares in a future,
    - appendix_<period>_<i>_sd.png:    the standard deviation of the shares.

Colour limits: the 2% and 98% quantiles of the panel (or of the row, for the evolution), symmetric for a change.
The relative change 100 (future - present) / present is masked where the present value is below MIN_PRESENT.

Run with an environment that has cartopy (e.g. neptune):
    python experiments/diagnostics/figures.py --results experiments/diagnostics/results
"""

import argparse
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import sys
import torch
import xarray as xr

from matplotlib.ticker import FormatStrFormatter
from pathlib import Path
from shapely.geometry import box

# Constrained layout for every figure, whatever the local matplotlib style (colorbars and labels inside the figure)
plt.rcParams["figure.constrained_layout.use"] = True

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# isort: split
from benthic.config import PATH_DATASET_COORDINATES
from benthic.data.traits import COMPOSITIONS, INDICES

PERIODS = {
    "ECE_hist_2008-2018": "Present\n2008–2018",
    "ECE_ssp126_2040-2050": "SSP1-2.6\n2040–2050",
    "ECE_ssp126_2090-2100": "SSP1-2.6\n2090–2100",
    "ECE_ssp585_2040-2050": "SSP5-8.5\n2040–2050",
    "ECE_ssp585_2090-2100": "SSP5-8.5\n2090–2100",
}
PRESENT = "ECE_hist_2008-2018"
EXTENT = [27.4, 33.7, 41.9, 46.7]
LAND, SEA = "#f4f4f4", "#c9ced3"
MIN_PRESENT = 0.01
PC = ccrs.PlateCarree()

NAMES = {
    "de": "Biodeposition", "mi": "Biomixing", "ir": "Bio-irrigation", "dep": "Deposit feeding", "total_abundance": "Total abundance",
    "body_mass": "Body mass", "life_span": "Life span", "sexuality": "Sexuality", "offspring_development": "Offspring development",
    "mobility": "Mobility", "posegrp": "Posegrp", "feeding_type": "Feeding type", "substratum_depth_occupancy": "Substratum depth",
    "endo_bioconstruction_type": "Bioconstruction type", "endo_bioconstruction_depth": "Bioconstruction depth",
    "sediment_mixing_type": "Sediment mixing", "ventilation_pumping": "Ventilation pumping",
}
POSEGRP = {"posegrp1": "episodic species", "posegrp2": "opportunists", "posegrp3": "precocial species"}
UNIT_ABUNDANCE = r"[?]"


def modality_label(trait: str, modality: str, first: bool) -> str:
    r"""Short label of a modality: its name without the trait, numbers as ranges."""
    if trait == "posegrp":
        return POSEGRP[modality].capitalize()
    text = modality.replace(trait + "_", "").replace("_", " ")
    parts = text.split()
    if parts and all(q.replace(".", "").isdigit() for q in parts):
        v = [f"{float(q):g}" for q in parts]
        return f"{v[0]}–{v[1]}" if len(v) == 2 else (f"< {v[0]}" if first else f"> {v[0]}")
    return text[0].upper() + text[1:]


def relative(future: np.ndarray, present: np.ndarray) -> np.ndarray:
    r"""Relative change since the present [%], masked where the present is below MIN_PRESENT."""
    return np.where(present >= MIN_PRESENT, 100 * (future - present) / np.where(present > 0, present, np.nan), np.nan)


class Plotter:
    r"""Maps on the grid of the run, with the stations."""

    def __init__(self, results: Path):
        self.out = results / "figures"
        self.out.mkdir(parents=True, exist_ok=True)
        self.maps = {p: xr.open_dataset(results / "maps" / f"{p}.nc") for p in PERIODS}
        lat2, lon2 = self.maps[PRESENT].nav_lat.values.copy(), self.maps[PRESENT].nav_lon.values.copy()
        lat2[lat2 <= 0], lon2[lon2 <= 0] = np.nan, np.nan
        self.lat, self.lon = np.nanmax(lat2, axis=1), np.nanmax(lon2, axis=0)
        self.stations = torch.load(PATH_DATASET_COORDINATES, weights_only=True).numpy()

    def field(self, period: str, name: str) -> np.ndarray:
        return self.maps[period][name].values.astype(float)

    def geography(self, ax, left, bottom, extent=EXTENT, size=9.5, ticks=([28, 30, 32], [42, 44, 46]), marker=2):
        ax.set_extent(extent, crs=PC)
        ax.set_facecolor(SEA)
        ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor=LAND, edgecolor="none", zorder=0.5)
        ax.add_feature(cfeature.COASTLINE.with_scale("10m"), edgecolor="black", linewidth=0.4, zorder=3)
        ax.add_feature(cfeature.BORDERS.with_scale("10m"), edgecolor="black", linewidth=0.25, linestyle=":", zorder=3)
        ax.add_feature(cfeature.RIVERS.with_scale("10m"), edgecolor="#4a6f8a", linewidth=0.5, zorder=3)
        ax.scatter(self.stations[:, 1], self.stations[:, 0], s=marker, c="white", edgecolors="black", linewidths=0.2, transform=PC, zorder=5)
        g = ax.gridlines(draw_labels=True, linewidth=0.4, color="black", alpha=0.2, xlocs=ticks[0], ylocs=ticks[1], zorder=4)
        g.top_labels = g.right_labels = False
        g.left_labels, g.bottom_labels = left, bottom
        g.xformatter = g.yformatter = FormatStrFormatter("%g")
        g.xlabel_style = g.ylabel_style = dict(size=size)

    def draw(self, ax, f, vmin, vmax, cmap):
        return ax.pcolormesh(self.lon, self.lat, f, cmap=cmap, vmin=vmin, vmax=vmax, transform=PC, shading="nearest", zorder=1)

    @staticmethod
    def limits(values: np.ndarray, signed: bool) -> tuple[float, float]:
        lo, hi = np.nanquantile(values, [0.02, 0.98])
        if signed:
            hi = max(abs(lo), abs(hi), 1e-6)
            lo = -hi
        return lo, hi

    def grid(self, rows, titles, labels, name, cmaps, own=False, signed=None, row_labels=None):
        r"""Rows of maps; one colour scale per row (labels[r]) or, with own, per panel (title of the panel).

        rows: list of rows, each a list of fields (None leaves the panel empty).
        titles: per-row list of panel titles, or one list for the first row only.
        """
        nr, nc = len(rows), max(len(r) for r in rows)
        signed = signed or [False] * nr
        height = (1.5 if own else 1.75) * nr + 0.15
        fig, axes = plt.subplots(nr, nc, figsize=(9.8, height), subplot_kw=dict(projection=PC), squeeze=False)
        if own:
            fig.get_layout_engine().set(wspace=0.12, hspace=0.08)
        for r, fields in enumerate(rows):
            present = [f for f in fields if f is not None]
            lo, hi = self.limits(np.stack(present), signed[r]) if present else (0, 1)
            used, image = [], None
            for c in range(nc):
                ax = axes[r, c]
                f = fields[c] if c < len(fields) else None
                if f is None:
                    ax.set_visible(False)
                    continue
                if np.isnan(f).all():
                    # e.g. a relative change masked everywhere: the share is below MIN_PRESENT in every cell
                    self.geography(ax, left=c == 0, bottom=r == nr - 1)
                    ax.text(0.5, 0.5, f"share < {MIN_PRESENT:g}\neverywhere", transform=ax.transAxes, ha="center", va="center", fontsize=8, zorder=6)
                    row_titles = titles[r] if titles and isinstance(titles[0], list) else (titles if r == 0 else None)
                    if row_titles:
                        ax.set_title(row_titles[c], fontsize=10)
                    continue
                vmin, vmax = self.limits(f, signed[r]) if own else (lo, hi)
                image = self.draw(ax, f, vmin, vmax, cmaps[r])
                first = c == 0 or (fields[0] is None and c == 1)
                below = r == nr - 1 or own or (r + 1 < nr and (c >= len(rows[r + 1]) or rows[r + 1][c] is None))
                self.geography(ax, left=first, bottom=(r == nr - 1) if own else below)
                row_titles = titles[r] if titles and isinstance(titles[0], list) else (titles if r == 0 else None)
                if row_titles:
                    ax.set_title(row_titles[c], fontsize=10)
                if own:
                    cax = ax.inset_axes([1.03, 0, 0.05, 1])
                    fig.colorbar(image, cax=cax, extend="both")
                    cax.tick_params(labelsize=8.5)
                used.append(ax)
            if not own and image is not None:
                cax = used[-1].inset_axes([1.04, 0, 0.045, 1])
                fig.colorbar(image, cax=cax, extend="both").set_label(labels[r], fontsize=9.5, rotation=270, labelpad=14)
                cax.tick_params(labelsize=8.5)
            if row_labels:
                first_ax = next(ax for ax in axes[r] if ax.get_visible())
                first_ax.annotate(row_labels[r].replace(" ", "\n", 1) if len(row_labels[r]) > 14 else row_labels[r], (0, 0.5), (-34, 0), xycoords="axes fraction", textcoords="offset points",
                                  ha="right", va="center", rotation=90, fontsize=10, fontweight="bold", multialignment="center")
        axes[-1, nc // 2].annotate(r"Longitude [$^\circ$E]", (0.5, 0), (0, -16), xycoords="axes fraction", textcoords="offset points",
                                   ha="center", va="top", fontsize=9)
        fig.text(-0.012 if not row_labels else -0.03, 0.5, r"Latitude [$^\circ$N]", rotation=90, ha="left", va="center", fontsize=9)
        fig.savefig(self.out / f"{name}.png", dpi=256, bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)

    # ----- Figures -----
    def stations_map(self):
        mask = np.isfinite(self.field(PRESENT, "de_mean"))
        LAT, LON = np.meshgrid(self.lat, self.lon, indexing="ij")
        azov_box = box(34.5, 45.2, 39.6, 47.5)  # the Sea of Azov is left uncoloured
        fig, ax = plt.subplots(figsize=(9.8, 4.4), subplot_kw=dict(projection=PC))
        ocean = [g.difference(azov_box) for g in cfeature.OCEAN.with_scale("10m").geometries()]
        ax.add_geometries(ocean, PC, facecolor="#dfe9f1", edgecolor="none", zorder=0)
        azov = (LON > 34.5) & (LAT > 45.2)
        ax.pcolormesh(self.lon, self.lat, np.where(mask & ~azov, 1.0, np.nan), cmap="Blues", vmin=0, vmax=4, transform=PC, shading="nearest", zorder=1)
        self.geography(ax, True, True, extent=[27.2, 42.0, 40.7, 47.3], size=9, ticks=(range(28, 43, 2), range(41, 48, 1)), marker=14)
        ax.set_facecolor(LAND)
        ax.annotate(r"Longitude [$^\circ$E]", (0.5, 0), (0, -18), xycoords="axes fraction", textcoords="offset points", ha="center", va="top", fontsize=10)
        ax.annotate(r"Latitude [$^\circ$N]", (0, 0.5), (-28, 0), xycoords="axes fraction", textcoords="offset points", ha="right", va="center", rotation=90, fontsize=10)
        fig.savefig(self.out / "stations.png", dpi=256, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)

    def evolution(self, variable: str, label: str, cmap: str):
        states = [self.field(p, f"{variable}_mean") for p in PERIODS]
        change = [None] + [relative(s, states[0]) for s in states[1:]]
        self.grid([states, change], list(PERIODS.values()), [label, r"Relative change [$\%$]"], f"evolution_{variable}", [cmap, "RdBu_r"], signed=[False, True])

    def appendix_indices(self, period: str, key: str):
        variables = [*INDICES, "total_abundance"]
        units = [r"[$-$]"] * len(INDICES) + [UNIT_ABUNDANCE]
        titles = [f"{NAMES[v]} {u}" for v, u in zip(variables, units)]
        means = [self.field(period, f"{v}_mean") for v in variables]
        sds = [self.field(period, f"{v}_sd") for v in variables]
        if period == PRESENT:
            self.grid([means], titles, None, f"appendix_{key}_indices", ["viridis"], own=True)
        else:
            change = [relative(m, self.field(PRESENT, f"{v}_mean")) for m, v in zip(means, variables)]
            self.grid([means, change], [titles, [f"{NAMES[v]} [%]" for v in variables]], None, f"appendix_{key}_indices", ["viridis", "RdBu_r"],
                      own=True, signed=[False, True])
        self.grid([sds], [f"{NAMES[v]}, SD {u}" for v, u in zip(variables, units)], None, f"appendix_{key}_indices_sd", ["magma"], own=True)

    def appendix_compositions(self, period: str, key: str, pairs: list):
        for i, pair in enumerate(pairs):
            rows, sd_rows, titles = [], [], []
            for trait in pair:
                modalities = COMPOSITIONS[trait]
                means = [self.field(period, f"{m}_mean") for m in modalities]
                if period != PRESENT:
                    means = [relative(f, self.field(PRESENT, f"{m}_mean")) for f, m in zip(means, modalities)]
                rows.append(means)
                sd_rows.append([self.field(period, f"{m}_sd") for m in modalities])
                titles.append([modality_label(trait, m, j == 0) for j, m in enumerate(modalities)])
            names = [NAMES[t] for t in pair]
            if period == PRESENT:
                self.grid(rows, titles, None, f"appendix_{key}_{i}", ["cividis"] * len(rows), own=True, row_labels=names)
            else:
                self.grid(rows, titles, None, f"appendix_{key}_{i}", ["RdBu_r"] * len(rows), own=True, signed=[True] * len(rows), row_labels=names)
            self.grid(sd_rows, titles, None, f"appendix_{key}_{i}_sd", ["magma"] * len(rows), own=True, row_labels=names)


PAIRS = [
    ["sexuality", "mobility"], ["offspring_development", "life_span"], ["body_mass", "posegrp"],
    ["feeding_type", "substratum_depth_occupancy"], ["sediment_mixing_type", "ventilation_pumping"],
    ["endo_bioconstruction_type", "endo_bioconstruction_depth"],
]
KEYS = {
    "ECE_hist_2008-2018": "present", "ECE_ssp126_2040-2050": "ssp126_2040", "ECE_ssp126_2090-2100": "ssp126_2090",
    "ECE_ssp585_2040-2050": "ssp585_2040", "ECE_ssp585_2090-2100": "ssp585_2090",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Figures of the maps of the final GP.")
    parser.add_argument("--results", type=str, default="experiments/diagnostics/results")
    parser.add_argument("--only", type=str, nargs="+", default=None, help="Subset of: stations evolution appendix.")
    args = parser.parse_args()

    sys.path.insert(0, "/gpfs/home/acad/ulg-mast/vmangele/.claude/plugins/cache/research/research/3.6.0/skills/create-figure")
    try:
        import plot_style  # noqa: F401  (sets the style of the figures)
    except ImportError:
        pass

    plotter = Plotter(Path(args.results))
    only = set(args.only or ["stations", "evolution", "appendix"])
    if "stations" in only:
        plotter.stations_map()
    if "evolution" in only:
        plotter.evolution("total_abundance", rf"Total abundance {UNIT_ABUNDANCE}", "viridis")
        for modality, title in POSEGRP.items():
            plotter.evolution(modality, rf"Share of {title} [$-$]", "cividis")
        for index in INDICES:
            plotter.evolution(index, rf"{NAMES[index]} [$-$]", "viridis")
    if "appendix" in only:
        for period, key in KEYS.items():
            plotter.appendix_indices(period, key)
            plotter.appendix_compositions(period, key, PAIRS)
    print(f"Figures in {plotter.out}")
