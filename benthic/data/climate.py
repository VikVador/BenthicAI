r"""Inputs from the HR climate run (EC-Earth, NW shelf; FOLDER_HR_RUNS of benthic/config).

The decadal features are built from the daily bottom fields by experiments/inputs/build_run_features.py, one file per
scenario and period, with for every wet cell and feature its value (mean over the years of the yearly
statistic) and its sigma (standard deviation over the years). read_run_features reads them;
run_station_features gives the stations the features of their nearest wet cell.
"""

import numpy as np
import xarray as xr

from scipy.spatial import cKDTree

# Daily variables of the HR run used for the decadal features, by short name (feature = <short>_<stat>)
RUN_VARIABLES = {
    "votemper": "votemper_bottom",
    "dox": "DOX_bottom",
    "poc": "POC_bottom",
    "par": "PAR_bottom",
    "fCSED": "fCSED",
    "sCSED": "sCSED",
    "botfluxPOC": "botfluxPOC",
    "botstress": "botstress",
}
RUN_STATS = ("mean", "std", "min")
# Name and unit of every variable of RUN_VARIABLES, for the figures
RUN_NAMES = {
    "votemper": ("Bottom temperature", r"[$^\circ$C]"),
    "dox": ("Bottom oxygen", r"[$\mathrm{mmol\,m^{-3}}$]"),
    "poc": ("Bottom POC", r"[$\mathrm{mmol\,C\,m^{-3}}$]"),
    "par": ("Bottom light", r"[$\mathrm{W\,m^{-2}}$]"),
    "fCSED": ("Fast sediment carbon", r"[$\mathrm{mmol\,C\,m^{-2}}$]"),
    "sCSED": ("Slow sediment carbon", r"[$\mathrm{mmol\,C\,m^{-2}}$]"),
    "botfluxPOC": ("Bottom POC flux", r"[$\mathrm{mmol\,C\,m^{-2}\,s^{-1}}$]"),
    "botstress": ("Bottom stress", r"[$\mathrm{N\,m^{-2}}$]"),
}
# Bottom oxygen below which a day is hypoxic (mmol O2 / m3), as DOX_bottom_hypoxia_days of the run files
HYPOXIA_THRESHOLD = 62.5
# Feature read from the grid of the run rather than from the decadal fields: depth of the cell (m), sigma 0.
# Not an input of the model.
DEPTH = "depth"


def nearest(lat_from, lon_from, lat_to, lon_to, return_km: bool = False):
    r"""Index of the nearest point of (lat_from, lon_from) for every point of (lat_to, lon_to) (and its distance in km)."""
    scale = np.cos(np.deg2rad(np.mean(lat_from)))
    tree = cKDTree(np.stack([lon_from * scale, lat_from], axis=1))
    distance, index = tree.query(np.stack([lon_to * scale, lat_to], axis=1))
    return (index, distance * 111.2) if return_km else index


def read_run_features(
    path: str, features: list, max_depth: float = np.inf
) -> tuple[np.ndarray, np.ndarray, tuple]:
    r"""Values and year-to-year sigmas of the features at every wet cell shallower than max_depth.

    Arguments:
        path: Decadal features of one scenario and period (build_run_features.py).

    Returns:
        X, S (n_cells, n_features) and the grid (lat2d, lon2d, cells), cells being the flat indices of the cells kept.
    """
    ds = xr.open_dataset(path)
    missing = [f for f in features if f not in ds and f != DEPTH]
    if missing:
        raise ValueError(
            f"{missing} not in {path} (available: {[v for v in ds.data_vars if not v.endswith('_sigma')]})"
        )
    lat2d, lon2d = ds.nav_lat.values, ds.nav_lon.values
    depth = ds.deptht.values.ravel()
    wet = ds["wet"].values.ravel().astype(bool)
    cells = np.where(wet & (depth <= max_depth))[0]
    value = lambda f: depth[cells] if f == DEPTH else ds[f].values.ravel()[cells]
    sigma = (
        lambda f: np.zeros(len(cells)) if f == DEPTH else ds[f"{f}_sigma"].values.ravel()[cells]
    )
    X = np.stack([value(f) for f in features], axis=1).astype(np.float64)
    S = np.stack([sigma(f) for f in features], axis=1).astype(np.float64)
    return X, S, (lat2d, lon2d, cells)


def run_station_features(
    path: str, features: list, coords: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Features of the stations: those of the nearest wet cell of the run.

    Arguments:
        path:   Decadal features of the training period (build_run_features.py).
        coords: (n_stations, >= 2) latitude and longitude of the stations.

    Returns:
        X, S (n_stations, n_features), values and year-to-year sigmas, and the flat index of the cell of every station.
    """
    X, S, (lat2d, lon2d, cells) = read_run_features(path, features)
    index, km = nearest(
        lat2d.ravel()[cells], lon2d.ravel()[cells], coords[:, 0], coords[:, 1], return_km=True
    )
    print(
        f"Inputs of the {len(index)} stations from {path}: {len(np.unique(index))} cells, "
        f"distance to the cell median {np.median(km):.2f} km, max {km.max():.2f} km"
    )
    return X[index], S[index], cells[index]
