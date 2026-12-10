r"""Script to draw a map of run_map.py in the layout of Figs. 8-11 of Chevalier et al. (2025).

Same panels as the paper (zoom on the NW shelf, one colour scale per panel):
    fig8_posegrp, fig9_offspring, fig10_substratum, fig11_indicators.

    - default: the present-day map (FOLDER_MAPS/present.nc), written as FOLDER_MAPS/paper_<fig>.png,
    - --map <projection>.nc --field future: the projected values,
    - --map <projection>.nc --field change: future - present (diverging scale centred on 0, symmetric
      per panel); cells where the change is not confident (p_increase between 0.1 and 0.9) are hatched
      with --hatch,
    - --field uncertainty: width of the 90% interval (q95 - q05) of the mapped values (the present for a
      present map, the future for a projection): the uncertainty of the model at every cell,
    - --field change_uncertainty: width of the 90% interval of the change (projections only),
    - --field relative_uncertainty: width of the 90% interval divided by the mapped value (100% = the interval is as
      wide as the value itself); cells where the value is below 0.02 are left blank (any width is huge there),
    - --field likelihood: the probability that the share increases (p_increase), in the classes of the IPCC
      calibrated language: very likely decrease (< 10%), likely decrease (10-33%), as likely as not (33-66%),
      likely increase (66-90%), very likely increase (> 90%). Best drawn on the *_propagated_decadal maps, whose
      probabilities include natural decadal variability.
For the uncertainty fields the "> 15 cm" panel is split into 15-30 cm and > 30 cm (interval widths do not add),
and a total-abundance figure is added (relative width, q95 - q05 divided by the mean).
With --hatch_mess, cells with MESS < 0 (an input outside the range of the stations; maps of run_map_hr.py)
are cross-hatched, as in the MESS maps of species distribution models. Maps of the HR-run model
(run_map_hr.py) are drawn with the outline of their own grid only (no hindcast bathymetry).
The sampled stations are marked as white dots (--no_stations to hide them).
Every change panel says how sure of the sign half of the cells are at least (median of max(p_increase, 1 - p_increase))
and the share of cells at >= 90%; every value panel gives the median half-width of the 90% interval.
Outputs are named <prefix>_<fig>.png in --out. Run from the root of the repository, e.g.
    python experiments/plot_paper_figures.py --map $MAPS/LR_ECE_ssp585_2090-2099_delta_pocpresent.nc --field change --out map_plots/paper_projections
"""

import argparse
import matplotlib
import numpy as np
import torch
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from pathlib import Path

# isort: split
from benthic.config import FOLDER_MAPS, PATH_DATASET_COORDINATES, PATH_MODEL_BATHYMETRY
from benthic.diagnostics.plot_debug import plot_stations

FIGS = {
    "fig8_posegrp": [("posegrp1", "Episodic"), ("posegrp2", "Opportunist"), ("posegrp3", "Precocial")],
    "fig9_offspring": [("offspring_development_planktotrophic", "Planktotrophic"), ("offspring_development_lecithotrophic", "Lecithotrophic"),
                       ("offspring_development_mixed_planktotrophic", "Mixed planktotrophic"), ("offspring_development_mixed_lecithotrophic", "Mixed lecithotrophic"),
                       ("offspring_development_internal", "Internal")],
    "fig10_substratum": [("substratum_depth_occupancy_0", "0 cm"), ("substratum_depth_occupancy_0_5", "0-5 cm"),
                         ("substratum_depth_occupancy_5_15", "5-15 cm"), ("deep", "> 15 cm")],
    "fig11_indicators": [("ir", "Bioirrigation"), ("mi", "Biomixing"), ("de", "Biodeposition"), ("dep", "Deposit feeding")],
}
LIKELIHOOD = ([0, 0.10, 0.33, 0.66, 0.90, 1.0], ["#1f5fae", "#8fb8e8", "#f0efec", "#f2a3a2", "#c22b2a"],
              ["very likely\ndecrease", "likely\ndecrease", "as likely\nas not", "likely\nincrease", "very likely\nincrease"])
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#2a78d6", "#f0efec", "#e34948"])


def field(m: xr.Dataset, var: str, prefix: str) -> np.ndarray:
    if var == "deep":
        return (m[f"{prefix}substratum_depth_occupancy_15_30"] + m[f"{prefix}substratum_depth_occupancy_30"]).values
    return m[f"{prefix}{var}"].values


def certainty(m: xr.Dataset, var: str, kind: str) -> str:
    r"""Certainty reached in at least half of the cells, for the panel title.

    change: the median over the cells of max(p_increase, 1 - p_increase), i.e. half of the cells are at least
    this sure of the direction of the change (a change is called confident from 90%).
    future: the median over the cells of the half-width of the 90% interval (values are +- this in half of the cells).
    """
    if kind == "change" and f"change_{var}_p_increase" in m:
        p = m[f"change_{var}_p_increase"].values
        sure = np.maximum(p, 1 - p)[np.isfinite(p)]
        return f"half of cells >= {np.median(sure):.0%} sure of sign; {np.mean((sure >= 0.9)):.0%} of cells >= 90%"
    if kind == "likelihood" and f"change_{var}_p_increase" in m:
        p = m[f"change_{var}_p_increase"].values
        sure = np.maximum(p, 1 - p)[np.isfinite(p)]
        return f"likely (>= 66%) in {np.mean(sure >= 0.66):.0%} of cells, very likely (>= 90%) in {np.mean(sure >= 0.9):.0%}"
    if kind == "relative_uncertainty" and f"{var}_q95" in m:
        rel = ((m[f"{var}_q95"] - m[f"{var}_q05"]) / m[var]).values
        return f"median width = {np.nanmedian(rel):.0%} of the value"
    if kind == "future" and f"{var}_q95" in m:
        half = 0.5 * (m[f"{var}_q95"] - m[f"{var}_q05"]).values
        return f"90% interval: +-{np.nanmedian(half):.2g} or less in half of cells"
    return ""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Maps in the layout of Chevalier et al. (2025), Figs. 8-11.")
    parser.add_argument("--map", default=str(FOLDER_MAPS / "present.nc"), help="NetCDF of run_map.py.")
    parser.add_argument("--field", default="future", choices=["future", "change", "uncertainty", "change_uncertainty", "relative_uncertainty", "likelihood"],
                        help="Predicted values, change future - present (projections only), or the width of their 90% interval.")
    parser.add_argument("--out", default=str(FOLDER_MAPS), help="Output folder.")
    parser.add_argument("--prefix", default=None, help="Prefix of the PNG names (default: paper, or the map name and field).")
    parser.add_argument("--hatch", action="store_true", help="With --field change, hatch the cells where the change is not confident.")
    parser.add_argument("--hatch_mess", action="store_true", help="Cross-hatch the cells with MESS < 0 (maps of run_map_hr.py).")
    parser.add_argument("--no_stations", action="store_true", help="Don't mark the sampled stations.")
    args = parser.parse_args()

    m = xr.open_dataset(args.map)
    name = Path(args.map).stem
    prefix = args.prefix or ("paper" if name == "present" else f"{name}_{args.field}")
    is_change = args.field == "change"
    is_uncertainty = args.field in ("uncertainty", "change_uncertainty")
    is_relative, is_likelihood = args.field == "relative_uncertainty", args.field == "likelihood"
    width_prefix = "change_" if args.field == "change_uncertainty" else ""
    figs = dict(FIGS)
    if is_uncertainty or is_relative or is_likelihood:
        figs["fig10_substratum"] = [p for p in FIGS["fig10_substratum"] if p[0] != "deep"] + [
            ("substratum_depth_occupancy_15_30", "15-30 cm"), ("substratum_depth_occupancy_30", "> 30 cm")]
        figs["abundance"] = [("total_abundance", "Total abundance (relative)")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lat, lon = m.lat.values, m.lon.values
    coords = None if args.no_stations else torch.load(PATH_DATASET_COORDINATES, weights_only=True).numpy()
    hr_run = "train_run" in m.attrs  # model trained on the HR run: nothing from the hindcast
    if args.hatch_mess and "mess" not in m:
        raise ValueError(f"{args.map} has no mess layer (made by run_map_hr.py)")
    if not hr_run:
        # Coastline and isobaths from the hindcast grid (the projection grids are coarser or cropped)
        grid = xr.open_dataset(FOLDER_MAPS / "present.nc")
        b = xr.open_dataset(PATH_MODEL_BATHYMETRY).bathymetry.values
        blat, blon = grid.lat.values, grid.lon.values

    for fig_name, panels in figs.items():
        n = len(panels)
        cols = 2 if n > 3 else n
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.6 * rows), squeeze=False)
        for ax, (var, title) in zip(axes.ravel(), panels):
            v = None if (is_uncertainty or is_likelihood) else np.ma.masked_invalid(field(m, var, "change_" if is_change else ""))
            if is_relative:
                rel = np.where(v > 0.02, (m[f"{var}_q95"] - m[f"{var}_q05"]).values / v, np.nan)
                pc = ax.pcolormesh(lon, lat, np.ma.masked_invalid(100 * rel), cmap="magma_r", vmin=0, vmax=150, shading="auto")
            elif is_likelihood:
                bounds, colors, names = LIKELIHOOD
                cmap = matplotlib.colors.ListedColormap(colors)
                pc = ax.pcolormesh(lon, lat, np.ma.masked_invalid(m[f"change_{var}_p_increase"].values), cmap=cmap,
                                   norm=matplotlib.colors.BoundaryNorm(bounds, cmap.N), shading="auto")
            elif is_uncertainty:
                w = (m[f"{width_prefix}{var}_q95"] - m[f"{width_prefix}{var}_q05"]).values
                if var == "total_abundance":
                    w = w / np.abs(m[f"{width_prefix}{var}" if not width_prefix else var].values)
                pc = ax.pcolormesh(lon, lat, np.ma.masked_invalid(w), cmap="magma_r", shading="auto")
            elif is_change:
                vmax = float(np.nanmax(np.abs(v))) or 1e-6
                pc = ax.pcolormesh(lon, lat, v, cmap=DIVERGING, norm=TwoSlopeNorm(0, -vmax, vmax), shading="auto")
                if args.hatch and var != "deep":
                    p = m[f"change_{var}_p_increase"].values
                    unsure = ((p > 0.1) & (p < 0.9)).astype(float)
                    ax.contourf(lon, lat, np.where(np.isfinite(p), unsure, np.nan), levels=[0.5, 1.5], colors="none", hatches=["////"])
            else:
                pc = ax.pcolormesh(lon, lat, v, cmap="viridis", shading="auto")
            if args.hatch_mess:
                novel = (m["mess"].values < 0).astype(float)
                ax.contourf(lon, lat, np.where(np.isfinite(m["mess"].values), novel, np.nan), levels=[0.5, 1.5], colors="none", hatches=["xxxx"])
            if hr_run:
                ax.contour(lon, lat, np.isfinite(m["total_abundance"].values).astype(float), levels=[0.5], colors="k", linewidths=0.7)
            else:
                ax.contour(blon, blat, np.nan_to_num(b, nan=0), levels=[50, 100, 200], colors="0.4" if (is_change or is_likelihood) else "w", linewidths=0.5)
                ax.contour(blon, blat, np.isfinite(b).astype(float), levels=[0.5], colors="k", linewidths=0.7)
            if coords is not None:
                plot_stations(ax, coords, size=6)
            ax.set_xlim(26.9, 32)
            ax.set_ylim(42, 46.9)
            note = certainty(m, var, args.field)
            ax.set_title(title + (f"\n{note}" if note else ""), fontsize=10 if not note else 9)
            cbar = fig.colorbar(pc, ax=ax, shrink=0.8)
            if is_change:
                cbar.set_label("change of share", fontsize=8)
            if is_relative:
                cbar.set_label("width of the 90% interval / value (%)", fontsize=8)
            if is_likelihood:
                cbar.set_ticks([(a + b) / 2 for a, b in zip(LIKELIHOOD[0][:-1], LIKELIHOOD[0][1:])], labels=LIKELIHOOD[2], fontsize=7)
                cbar.set_label("probability of an increase", fontsize=8)
            if is_uncertainty:
                cbar.set_label("width of the 90% interval" + (" / mean" if var == "total_abundance" else ""), fontsize=8)
        for ax in axes.ravel()[n:]:
            ax.axis("off")
        if prefix != "paper":
            label = name.replace("_delta_pocpresent", "").replace("_", " ")
            what = {"future": "projected value", "change": "change since today", "uncertainty": "uncertainty (width of the 90% interval)",
                    "change_uncertainty": "uncertainty of the change (width of the 90% interval)",
                    "relative_uncertainty": "uncertainty relative to the value (width of the 90% interval / value)",
                    "likelihood": "likelihood of an increase since today"}[args.field]
            fig.suptitle(f"{label}: {what}"
                         + (" (hatched = not confident)" if is_change and args.hatch else "")
                         + (" (cross-hatched = MESS < 0)" if args.hatch_mess else ""), fontsize=11)
        fig.tight_layout()
        fig.savefig(out / f"{prefix}_{fig_name}.png", dpi=80)
        plt.close(fig)
    print(f"Written {out}/{prefix}_fig*.png")
