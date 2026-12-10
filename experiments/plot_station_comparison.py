r"""Script to compare the observed stations with the present-day map and with the cross-validation predictions.

Two comparisons, written to --out (default map_plots/stations/):

1. Observed stations over the present map (FOLDER_MAPS/present.nc), always:
    - stations_on_map.png: the map with the stations drawn as dots, on the same colour scale,
    - stations_vs_map.png: observed value against the map value at the nearest cell,
    - stations_vs_map.csv: per variable, R^2 and Spearman correlation of map vs observed.
   The map is fitted on all 193 stations, so this shows how much the map smooths the data
   (in-sample), not its predictive skill.

2. Cross-validation errors, when --predictions is given (a <name>_predictions.csv from
   run_gp_classifier.py):
    - cv_residuals_map.png: observed - predicted at every station, the prediction coming from a
      model that did not see the station (mean over the repetitions),
    - cv_residuals_depth.png: the same errors against depth,
    - cv_residuals.csv: per variable, R^2 and the Spearman correlation of the errors with depth,
      latitude and longitude (a clear correlation = errors that cluster in space).
   Only the 173 stations outside test fold 0 are predicted in cross-validation.

Abundance is compared on a log10 scale (its error is log10(observed / predicted)). Stations at the
same location are averaged before plotting. Run from the root of the repository:

    python experiments/plot_station_comparison.py --predictions gpc_exp_pred_predictions.csv
"""

import argparse
import matplotlib
import numpy as np
import pandas as pd
import torch
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.colors import LogNorm, TwoSlopeNorm
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

# isort: split
from benthic.config import FOLDER_MAPS, PATH_DATASET_COORDINATES, PATH_DATASET_TRAIN_VAL, PATH_MODEL_BATHYMETRY
from benthic.data.const import DATASET_OUTPUT_VARIABLES, OUTPUT_EFFECT_GROUPS
from benthic.data.tools import from_zarr_to_numpy

VARIABLES = [
    "total_abundance",
    "posegrp2",
    "sexuality_gonochorism",
    "mobility_immobile",
    "offspring_development_lecithotrophic",
    "substratum_depth_occupancy_0",
    "sediment_mixing_type_none_share",
    "de",
    "ir",
]
BOX = (27.4, 31.7, 42.0, 46.7)  # lon_min, lon_max, lat_min, lat_max: the stations' area


def observed_fields(y: np.ndarray) -> dict:
    r"""Observed outputs, plus total_abundance and the effect shares, as in the maps."""
    index = {v: i for i, v in enumerate(DATASET_OUTPUT_VARIABLES)}
    fields = {v: y[:, i] for v, i in index.items()}
    total = y[:, [index[m] for m in next(iter(OUTPUT_EFFECT_GROUPS.values()))]].sum(axis=1)
    fields["total_abundance"] = total
    for modalities in OUTPUT_EFFECT_GROUPS.values():
        for m in modalities:
            fields[f"{m}_share"] = y[:, index[m]] / np.where(total > 0, total, np.nan)
    return fields


def by_location(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    r"""Mean of the columns over the stations sharing a location."""
    return df.groupby(["lat", "lon"], as_index=False).agg({**{c: "mean" for c in columns}, "depth": "mean"})


def r2(obs: np.ndarray, pred: np.ndarray) -> float:
    ok = np.isfinite(obs) & np.isfinite(pred)
    return 1 - np.sum((obs[ok] - pred[ok]) ** 2) / np.sum((obs[ok] - obs[ok].mean()) ** 2)


def background(ax, lon, lat, bathymetry):
    r"""Coastline and 50/100/200 m isobaths, zoomed on the stations' area."""
    ax.contour(lon, lat, np.nan_to_num(bathymetry, nan=0), levels=[50, 100, 200], colors="0.5", linewidths=0.4)
    ax.contour(lon, lat, np.isfinite(bathymetry).astype(float), levels=[0.5], colors="k", linewidths=0.7)
    ax.set_xlim(BOX[0], BOX[1])
    ax.set_ylim(BOX[2], BOX[3])
    ax.set_aspect(1 / np.cos(np.deg2rad(44.5)))
    ax.tick_params(labelsize=7)


def grid_of(n: int, size: float = 4.2):
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, size * rows), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    return fig, axes.ravel()


def label(name: str) -> str:
    return name.replace("_", " ")


# ===================
#        MAIN
# ===================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Observed stations vs present map, and maps of the cross-validation errors.")
    parser.add_argument("--variables", nargs="+", default=VARIABLES, help="Outputs to compare (names of present.nc).")
    parser.add_argument("--map", type=str, default=str(FOLDER_MAPS / "present.nc"), help="Present-day map.")
    parser.add_argument("--predictions", type=str, default=None, help="<name>_predictions.csv of run_gp_classifier.py.")
    parser.add_argument("--model", type=str, default="classifier", help="Model of the predictions CSV to map.")
    parser.add_argument("--out", type=str, default="map_plots/stations", help="Output folder of the figures and tables.")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    m = xr.open_dataset(args.map)
    lat, lon = m.lat.values, m.lon.values
    bathymetry = xr.open_dataset(PATH_MODEL_BATHYMETRY).bathymetry.values
    coords = torch.load(PATH_DATASET_COORDINATES, weights_only=True).numpy()
    y = from_zarr_to_numpy(xr.open_zarr(PATH_DATASET_TRAIN_VAL), DATASET_OUTPUT_VARIABLES)
    obs = pd.DataFrame({"lat": coords[:, 0], "lon": coords[:, 1], "depth": coords[:, 2], **observed_fields(y)})
    variables = [v for v in args.variables if v in m and v in obs]
    if missing := set(args.variables) - set(variables):
        print(f"Skipped (not in the map or the data): {', '.join(sorted(missing))}")

    # Nearest wet cell of every station (in degrees, fine at this scale)
    wet = np.isfinite(m[variables[0]].values)
    tree = cKDTree(np.column_stack([lat[wet], lon[wet]]))
    distance, nearest = tree.query(coords[:, :2])
    print(f"Nearest map cell: median {np.median(distance) * 111:.1f} km, max {distance.max() * 111:.1f} km")
    for v in variables:
        obs[f"map_{v}"] = m[v].values[wet][nearest]

    # ---------- 1. Stations over the present map ----------
    loc = by_location(obs, variables + [f"map_{v}" for v in variables])
    rows = []
    fig, axes = grid_of(len(variables))
    fig_s, axes_s = grid_of(len(variables), size=3.4)
    for ax, ax_s, v in zip(axes, axes_s, variables):
        field = np.ma.masked_invalid(m[v].values)
        if v == "total_abundance":
            values = np.concatenate([field.compressed(), loc[v].values])
            values = values[values > 0]
            norm = LogNorm(*np.percentile(values, [2, 98]))
        else:
            values = np.concatenate([field.compressed(), loc[v].dropna().values])
            norm = plt.Normalize(*np.percentile(values, [2, 98]))
        pc = ax.pcolormesh(lon, lat, field, cmap="viridis", norm=norm, shading="auto")
        ax.scatter(loc["lon"], loc["lat"], c=loc[v], cmap="viridis", norm=norm, s=22, edgecolors="w", linewidths=0.6)
        background(ax, lon, lat, bathymetry)
        ax.set_title(label(v), fontsize=9)
        fig.colorbar(pc, ax=ax, shrink=0.75)

        o, p = obs[v].values, obs[f"map_{v}"].values
        if v == "total_abundance":
            o, p = np.log10(np.where(o > 0, o, np.nan)), np.log10(p)
        ok = np.isfinite(o) & np.isfinite(p)
        rows.append({"variable": v, "r2_map_vs_obs": r2(o, p), "spearman": spearmanr(o[ok], p[ok])[0],
                     "std_obs": np.std(o[ok]), "std_map": np.std(p[ok]), "n": int(ok.sum())})
        ax_s.scatter(p, o, s=10, alpha=0.6)
        lims = [np.nanmin([o, p]), np.nanmax([o, p])]
        ax_s.plot(lims, lims, "k--", lw=0.7)
        ax_s.set_xlabel("map at the station" + (" (log10)" if v == "total_abundance" else ""), fontsize=8)
        ax_s.set_ylabel("observed", fontsize=8)
        ax_s.set_title(f"{label(v)}  R²={rows[-1]['r2_map_vs_obs']:.2f}", fontsize=9)
        ax_s.tick_params(labelsize=7)
    fig.suptitle("Present map (fitted on all stations) with the observed stations, same colour scale", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "stations_on_map.png", dpi=110)
    fig_s.suptitle("Observed vs map at the nearest cell (in-sample)", fontsize=11)
    fig_s.tight_layout()
    fig_s.savefig(out / "stations_vs_map.png", dpi=110)
    plt.close("all")
    table = pd.DataFrame(rows)
    table.to_csv(out / "stations_vs_map.csv", index=False)
    print("\nPresent map vs observed stations (in-sample; std_map < std_obs = the map smooths)")
    print(table.round(3).to_string(index=False))

    # ---------- 2. Cross-validation errors ----------
    if args.predictions:
        pred = pd.read_csv(args.predictions)
        pred = pred[(pred["model"] == args.model) & pred["output"].isin(variables)].copy()
        if pred.empty:
            raise SystemExit(f"No rows for model {args.model} and these variables in {args.predictions}")
        log = pred["output"] == "total_abundance"
        pred.loc[log, ["observed", "predicted"]] = np.log10(pred.loc[log, ["observed", "predicted"]].clip(lower=1e-3))
        pred["error"] = pred["observed"] - pred["predicted"]
        # Each station is predicted once per repetition: mean over the repetitions
        station = pred.groupby(["output", "station", "lat", "lon", "depth"], as_index=False)[["observed", "predicted", "error"]].mean()
        cv_vars = [v for v in variables if v in set(station["output"])]
        print(f"\nCross-validation errors of {args.model}: {station['station'].nunique()} stations, "
              f"{pred['repetition'].nunique()} repetitions")

        rows = []
        fig, axes = grid_of(len(cv_vars))
        fig_d, axes_d = grid_of(len(cv_vars), size=3.4)
        for ax, ax_d, v in zip(axes, axes_d, cv_vars):
            s = station[station["output"] == v].dropna(subset=["error"])
            loc = s.groupby(["lat", "lon"], as_index=False)["error"].mean()
            vmax = np.percentile(np.abs(loc["error"]), 98)
            sc = ax.scatter(loc["lon"], loc["lat"], c=loc["error"], cmap="RdBu_r", norm=TwoSlopeNorm(0, -vmax, vmax),
                            s=26, edgecolors="k", linewidths=0.4)
            background(ax, lon, lat, bathymetry)
            ax.set_title(label(v) + (" (log10)" if v == "total_abundance" else ""), fontsize=9)
            fig.colorbar(sc, ax=ax, shrink=0.75, label="observed - predicted")

            ax_d.scatter(s["depth"], s["error"], s=10, alpha=0.6)
            ax_d.axhline(0, color="k", lw=0.7)
            ax_d.set_xlabel("depth (m)", fontsize=8)
            ax_d.set_ylabel("observed - predicted", fontsize=8)
            ax_d.set_title(label(v), fontsize=9)
            ax_d.tick_params(labelsize=7)

            rows.append({
                "variable": v, "r2_cv": r2(s["observed"].values, s["predicted"].values),
                "mean_error": s["error"].mean(),
                "spearman_error_depth": spearmanr(s["error"], s["depth"])[0],
                "spearman_error_lat": spearmanr(s["error"], s["lat"])[0],
                "spearman_error_lon": spearmanr(s["error"], s["lon"])[0],
                "n": len(s),
            })
        fig.suptitle(f"Cross-validation errors ({args.model}): red = model too low, blue = model too high", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / "cv_residuals_map.png", dpi=110)
        fig_d.suptitle("Cross-validation errors against depth", fontsize=11)
        fig_d.tight_layout()
        fig_d.savefig(out / "cv_residuals_depth.png", dpi=110)
        plt.close("all")
        table = pd.DataFrame(rows)
        table.to_csv(out / "cv_residuals.csv", index=False)
        print("Errors vs depth, latitude, longitude (Spearman; |rho| > ~0.2 with 173 stations = spatial structure left)")
        print(table.round(3).to_string(index=False))

    print(f"\nWritten to {out}/")
