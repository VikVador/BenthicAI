r"""Style and maps of the figures: the present and the four futures of the final GP (experiments/training/train.py).

    - style:  the matplotlib style of every figure (one font size, mathematics in Computer Modern),
    - Maps:   the fields of the maps of the final GP on the grid of the run, the geography (coasts, borders, rivers,
              stations), and block, the present as a large map with the four futures as a 2 x 2 grid, one colorbar,
    - relative, relative_sd: the relative change since the present and the relative standard deviation [%].

Maps need cartopy (a dependency of the package).
"""

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr

from cartopy.mpl.feature_artist import FeatureArtist
from matplotlib.ticker import FormatStrFormatter
from pathlib import Path

# isort: split
from benthic.config import PATH_DATASET_COORDINATES

# fmt: off
#
# ----- The five maps of the final GP: present, then the futures as rows (scenarios) and columns (periods)
#
PERIODS = {
    "ECE_hist_2008-2018":   "Present\n2008–2018",
    "ECE_ssp126_2040-2050": "SSP1-2.6\n2040–2050",
    "ECE_ssp126_2090-2100": "SSP1-2.6\n2090–2100",
    "ECE_ssp585_2040-2050": "SSP5-8.5\n2040–2050",
    "ECE_ssp585_2090-2100": "SSP5-8.5\n2090–2100",
}
PRESENT   = "ECE_hist_2008-2018"
FUTURES   = [["ECE_ssp126_2040-2050", "ECE_ssp126_2090-2100"], ["ECE_ssp585_2040-2050", "ECE_ssp585_2090-2100"]]
SCENARIOS = ["SSP1-2.6", "SSP5-8.5"]
DECADES   = ["2040–2050", "2090–2100"]

# ----- Geography: the NW shelf, land and sea colours, the projection
#
EXTENT    = [27.4, 33.7, 41.9, 46.7]
LAND, SEA = "#f4f4f4", "#c9ced3"
PC        = ccrs.PlateCarree()

# ----- Relative quantities [%] are masked where the present value (the mean) is below MIN_PRESENT
#
MIN_PRESENT = 0.01
RELATIVE_SD = r"Relative SD [$\%$]"

# ----- Size of the figures of the paper: the full width of a page, the height of one block, one font size
#
WIDTH, BLOCK, FONT = 7.2, 2.55, 8
# fmt: on

STYLE = {
    "font.size": 10,
    "mathtext.fontset": "cm",
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.titlepad": 8,
    "axes.labelpad": 8,
    "xtick.major.pad": 4,
    "ytick.major.pad": 4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "figure.dpi": 110,
    "savefig.dpi": 256,
    "figure.constrained_layout.h_pad": 0.08,
    "figure.constrained_layout.w_pad": 0.08,
    "figure.constrained_layout.hspace": 0.06,
    "figure.constrained_layout.wspace": 0.04,
}


def style(constrained: bool = True):
    r"""Sets the style of the figures; constrained=False for the figures laid out by hand (paper)."""
    plt.rcParams.update(STYLE)
    plt.rcParams["figure.constrained_layout.use"] = constrained


def bold(name: str) -> str:
    r"""A name in bold mathematics (in the font of the text with set_math_fontfamily), hyphens kept as text."""
    return "-".join(r"$\mathbf{" + part.replace(" ", r"\ ") + "}$" for part in name.split("-"))


def relative(future: np.ndarray, present: np.ndarray) -> np.ndarray:
    r"""Relative change 100 (future - present) / present [%], masked where the present is below MIN_PRESENT."""
    safe = np.where(present > 0, present, np.nan)
    return np.where(present >= MIN_PRESENT, 100 * (future - present) / safe, np.nan)


def relative_sd(sd: np.ndarray, mean: np.ndarray) -> np.ndarray:
    r"""Relative standard deviation 100 SD / mean [%], masked where the mean is below MIN_PRESENT."""
    return np.where(mean >= MIN_PRESENT, 100 * sd / np.where(mean > 0, mean, np.nan), np.nan)


def save(fig, path: Path, formats: tuple = ("pdf", "png"), **kwargs):
    r"""Saves a figure of the paper in every format (PDF and PNG at 300 dpi), then closes it."""
    for ext in formats:
        fig.savefig(
            path.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.03, **kwargs
        )
    plt.close(fig)


class Maps:
    r"""The maps of the final GP (<results>/maps/<scenario>_<period>.nc) and the stations, on the grid of the run."""

    def __init__(self, results: Path):
        self.out = results / "figures"
        self.out.mkdir(parents=True, exist_ok=True)
        self.maps = {p: xr.open_dataset(results / "maps" / f"{p}.nc") for p in PERIODS}
        lat2, lon2 = (
            self.maps[PRESENT].nav_lat.values.copy(),
            self.maps[PRESENT].nav_lon.values.copy(),
        )
        lat2[lat2 <= 0], lon2[lon2 <= 0] = np.nan, np.nan
        self.lat, self.lon = np.nanmax(lat2, axis=1), np.nanmax(lon2, axis=0)
        self.stations = torch.load(PATH_DATASET_COORDINATES, weights_only=True).numpy()

    def field(self, period: str, name: str) -> np.ndarray:
        return self.maps[period][name].values.astype(float)

    def geography(
        self,
        ax,
        left: bool,
        bottom: bool,
        extent: list = EXTENT,
        size: float = 9.5,
        ticks: tuple = ([28, 30, 32], [42, 44, 46]),
        marker: float = 2,
        rivers: str = "#4a6f8a",
        stations: bool = True,
    ):
        r"""Sea, land, coasts, borders, rivers (rasterized: light PDFs), the stations, and the ticks on the left and
        bottom sides only if asked."""
        ax.set_extent(extent, crs=PC)
        ax.set_facecolor(SEA)
        ax.add_feature(
            cfeature.LAND.with_scale("10m"), facecolor=LAND, edgecolor="none", zorder=0.5
        )
        ax.add_feature(
            cfeature.COASTLINE.with_scale("10m"), edgecolor="black", linewidth=0.4, zorder=3
        )
        ax.add_feature(
            cfeature.BORDERS.with_scale("10m"),
            edgecolor="black",
            linewidth=0.25,
            linestyle=":",
            zorder=3,
        )
        width = 0.3 if rivers == "black" else 0.5
        ax.add_feature(
            cfeature.RIVERS.with_scale("10m"), edgecolor=rivers, linewidth=width, zorder=3
        )
        for child in ax.get_children():
            if isinstance(child, FeatureArtist):
                child.set_rasterized(True)
        if stations:
            ax.scatter(
                self.stations[:, 1],
                self.stations[:, 0],
                s=marker,
                c="white",
                edgecolors="black",
                linewidths=0.2,
                transform=PC,
                zorder=5,
            )
        g = ax.gridlines(
            draw_labels=True,
            linewidth=0.4,
            color="black",
            alpha=0.2,
            xlocs=ticks[0],
            ylocs=ticks[1],
            zorder=4,
        )
        g.top_labels = g.right_labels = False
        g.left_labels, g.bottom_labels = left, bottom
        g.xformatter = g.yformatter = FormatStrFormatter("%g")
        g.xlabel_style = g.ylabel_style = dict(size=size)

    def draw(self, ax, f: np.ndarray, cmap, norm):
        return ax.pcolormesh(
            self.lon,
            self.lat,
            f,
            cmap=cmap,
            norm=norm,
            transform=PC,
            shading="nearest",
            zorder=1,
            rasterized=True,
        )

    def overlay(self, ax, period: str, name: str):
        r"""Drawn over every map of a block (nothing here)."""

    def block(
        self,
        fig,
        spec,
        fields: dict,
        cmap,
        norm,
        label: str,
        name: str = "",
        extend: str = "both",
        ticks=None,
        labelpad: float = 15,
        top: bool = True,
        bottom: bool = True,
    ):
        r"""The present (large, with the stations) and the 4 futures (2 x 2) of {period: field} in a gridspec cell,
        with one colorbar.

        Blocks stacked in a figure share their axes: only the top blocks have the column titles, only the bottom
        ones the longitudes. The name of the variable is passed to overlay.
        """
        inner = spec.subgridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.07], wspace=0.06, hspace=0.08)
        big = fig.add_subplot(inner[:, 0:2], projection=PC)
        image = self.draw(big, fields[PRESENT], cmap, norm)
        self.geography(big, left=True, bottom=bottom, size=FONT, rivers="black")
        self.overlay(big, PRESENT, name)
        if top:
            big.set_title("2008–2018", fontsize=FONT + 1)
        big.annotate(
            r"Latitude [$^\circ$N]",
            (0, 0.5),
            (-21, 0),
            xycoords="axes fraction",
            textcoords="offset points",
            rotation=90,
            ha="right",
            va="center",
            fontsize=FONT,
        )
        if bottom:
            big.annotate(
                r"Longitude [$^\circ$E]",
                (0.5, 0),
                (0, -17),
                xycoords="axes fraction",
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=FONT,
            )
        for r, row in enumerate(FUTURES):
            for c, period in enumerate(row):
                ax = fig.add_subplot(inner[r, 2 + c], projection=PC)
                self.draw(ax, fields[period], cmap, norm)
                self.geography(
                    ax,
                    left=False,
                    bottom=bottom and r == 1,
                    size=FONT - 1,
                    rivers="black",
                    stations=False,
                )
                self.overlay(ax, period, name)
                if bottom and r == 1 and c == 0:
                    ax.annotate(
                        r"Longitude [$^\circ$E]",
                        (1.04, 0),
                        (0, -17),
                        xycoords="axes fraction",
                        textcoords="offset points",
                        ha="center",
                        va="top",
                        fontsize=FONT,
                    )
                if top and r == 0:
                    ax.set_title(DECADES[c], fontsize=FONT + 1)
                ax.annotate(
                    SCENARIOS[r],
                    (0, 1),
                    (2.5, -2.5),
                    xycoords="axes fraction",
                    textcoords="offset points",
                    ha="left",
                    va="top",
                    fontsize=FONT - 3,
                    fontweight="bold",
                    bbox=dict(
                        boxstyle="square,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8
                    ),
                )
        cax = fig.add_subplot(inner[:, 4])
        bar = fig.colorbar(image, cax=cax, extend=extend, ticks=ticks)
        bar.set_label(label, fontsize=FONT, rotation=270, labelpad=labelpad)
        bar.ax.yaxis.label.set_math_fontfamily("dejavusans")  # a bold name in the font of the text
        bar.ax.tick_params(labelsize=FONT - 1)
        cax.set_box_aspect(None)
