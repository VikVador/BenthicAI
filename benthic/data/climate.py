r"""Inputs from the climate runs.

1. Daily climatologies (clim_dayofyear_*.nc): projection_features, used by the older modes of
   experiments/run_map.py.
2. HR run experiments (only the EC-Earth HR run, see FOLDER_HR_RUNS): decadal features built from the
   daily data by experiments/build_run_features.py, one file per scenario and period, with for every
   cell and feature its value (mean over the years of the yearly statistic) and its sigma (standard
   deviation over the years). read_run_features reads them; run_station_features gives the stations
   the features of their nearest wet cell. Nothing else (no other model, no sediment) is used.
"""

import numpy as np
import xarray as xr

from scipy.spatial import cKDTree

# isort: split
from benthic.data.tools import extract_temporal_statistics

# Variables of the daily climatologies of the climate runs, for each input variable
PROJECTION_VARIABLES = {
    "votemper":   "votemper_bottom_mean",
    "vosaline":   "vosaline_bottom_mean",
    "dox":        "DOX_bottom_mean",
    "par":        "PAR_bottom_mean",
    "sCSED":      "sCSED_mean",
    "fCSED":      "fCSED_mean",
    "botfluxPOC": "botfluxPOC_mean",
    "botstress":  "botstress_mean",
}

# Static inputs, which do not change in the future (sediment), taken from the hindcast or the stations
STATIC_FEATURES = ("gravel", "mud_sand_ratio", "bathymetry")


def split_feature(feature: str) -> tuple[str, str | None]:
    r"""'dox_mean' -> ('dox', 'mean'), 'gravel' -> ('gravel', None)."""
    if feature in STATIC_FEATURES:
        return feature, None
    variable, stat = feature.rsplit("_", 1)
    return variable, stat


def projection_features(path: str, features: list, max_depth: float = np.inf) -> tuple[np.ndarray, tuple]:
    r"""Features of every bottom cell of a climate run (clim_dayofyear_*.nc), shallower than max_depth.

    Annual statistics over the days of the climatology of the daily means, as for the stations.
    Static features are left NaN (filled from the hindcast by the caller), except bathymetry.

    Returns:
        X (n_cells, n_features) and the grid (lat2d, lon2d, cells), cells being the flat indices
        of the cells kept.
    """
    ds = xr.open_dataset(path)
    lat2d, lon2d = ds.nav_lat.values, ds.nav_lon.values
    depth = ds.deptht.values.ravel()
    wet = np.isfinite(ds["DOX_bottom_mean"].isel(dayofyear=0).values.ravel()) & (lat2d.ravel() > 0)
    cells = np.where(wet & (depth <= max_depth))[0]

    columns = []
    for feature in features:
        variable, stat = split_feature(feature)
        if stat is None:
            columns.append(depth[cells] if variable == "bathymetry" else np.full(len(cells), np.nan))
            continue
        da = ds[PROJECTION_VARIABLES[variable]]
        values = da.transpose("y", "x", "dayofyear").values.reshape(-1, da.sizes["dayofyear"])[cells]
        columns.append(extract_temporal_statistics(xr.DataArray(values), [stat])[:, 0])
    return np.stack(columns, axis=1), (lat2d, lon2d, cells)


def nearest(lat_from, lon_from, lat_to, lon_to, return_km: bool = False):
    r"""Index of the nearest point of (lat_from, lon_from) for every point of (lat_to, lon_to) (and its distance in km)."""
    scale = np.cos(np.deg2rad(np.mean(lat_from)))
    tree = cKDTree(np.stack([lon_from * scale, lat_from], axis=1))
    distance, index = tree.query(np.stack([lon_to * scale, lat_to], axis=1))
    return (index, distance * 111.2) if return_km else index


# Daily variables of the HR run used for the decadal features, by short name (feature = <short>_<stat>)
RUN_VARIABLES = {
    "votemper":   "votemper_bottom",
    "dox":        "DOX_bottom",
    "poc":        "POC_bottom",
    "par":        "PAR_bottom",
    "fCSED":      "fCSED",
    "sCSED":      "sCSED",
    "botfluxPOC": "botfluxPOC",
    "botstress":  "botstress",
}
RUN_STATS = ("mean", "std", "min")
# Bottom oxygen below which a day is hypoxic (mmol O2 / m3), as DOX_bottom_hypoxia_days of the run files
HYPOXIA_THRESHOLD = 62.5


def read_run_features(path: str, features: list, max_depth: float = np.inf) -> tuple[np.ndarray, np.ndarray, tuple]:
    r"""Values and year-to-year sigmas of the features at every wet cell shallower than max_depth.

    Arguments:
        path: Decadal features of one scenario and period (build_run_features.py).

    Returns:
        X, S (n_cells, n_features) and the grid (lat2d, lon2d, cells), cells being the flat indices of the cells kept.
    """
    ds = xr.open_dataset(path)
    missing = [f for f in features if f not in ds]
    if missing:
        raise ValueError(f"{missing} not in {path} (available: {[v for v in ds.data_vars if not v.endswith('_sigma')]})")
    lat2d, lon2d = ds.nav_lat.values, ds.nav_lon.values
    depth = ds.deptht.values.ravel()
    wet = ds["wet"].values.ravel().astype(bool)
    cells = np.where(wet & (depth <= max_depth))[0]
    X = np.stack([ds[f].values.ravel()[cells] for f in features], axis=1).astype(np.float64)
    S = np.stack([ds[f"{f}_sigma"].values.ravel()[cells] for f in features], axis=1).astype(np.float64)
    return X, S, (lat2d, lon2d, cells)


def run_station_features(path: str, features: list, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Features of the stations: those of the nearest wet cell of the run.

    Arguments:
        path:   Decadal features of the training period (build_run_features.py).
        coords: (n_stations, >= 2) latitude and longitude of the stations.

    Returns:
        X, S (n_stations, n_features), values and year-to-year sigmas, and the flat index of the cell of every station.
    """
    X, S, (lat2d, lon2d, cells) = read_run_features(path, features)
    index, km = nearest(lat2d.ravel()[cells], lon2d.ravel()[cells], coords[:, 0], coords[:, 1], return_km=True)
    print(f"Inputs of the {len(index)} stations from {path}: {len(np.unique(index))} cells, "
          f"distance to the cell median {np.median(km):.2f} km, max {km.max():.2f} km")
    return X[index], S[index], cells[index]
