r"""The stations (inputs, outputs, groups) and the nested grouped k-fold splits."""

import numpy as np
import pandas as pd
import torch
import xarray as xr

# isort: split
from benthic.config import (
    PATH_DATASET_COORDINATES,
    PATH_DATASET_TRAIN_VAL,
    PATH_RUN_FEATURES_TRAIN,
)
from benthic.data.climate import run_station_features
from benthic.data.const import DATASET_OUTPUT_VARIABLES
from benthic.data.tools import from_zarr_to_numpy


def load_stations(features: list) -> dict:
    r"""Inputs, outputs and groups of the 193 stations.

    The inputs of a station are the decadal features of its nearest wet cell of the present of the HR run
    (ECE_hist, 2008-2018). Stations of the same cell have identical inputs and form a group.

    Arguments:
        features: Names of the input features (e.g. MODEL_FEATURES).

    Returns:
        X (n, d), y (n, 55), groups (n,) the flat index of the cell of every station, coords (n, 3) lat, lon, depth.
    """
    coords = torch.load(PATH_DATASET_COORDINATES, weights_only=True).numpy()
    y = from_zarr_to_numpy(xr.open_zarr(PATH_DATASET_TRAIN_VAL), DATASET_OUTPUT_VARIABLES)
    X, _, cells = run_station_features(str(PATH_RUN_FEATURES_TRAIN), features, coords)
    return {"X": X, "y": y, "groups": cells, "coords": coords}


def group_kfold(groups: np.ndarray, n_splits: int, seed: int) -> np.ndarray:
    r"""Fold of every station, every group in a single fold.

    The groups are shuffled, then each goes to the fold with the fewest stations so far, so that folds stay
    balanced even with groups of different sizes.

    Arguments:
        groups:   (n,) group label of every station.
        n_splits: Number of folds.
        seed:     Seed of the shuffle.

    Returns:
        (n,) fold of every station, in [0, n_splits).
    """
    unique = np.unique(groups)
    if len(unique) < n_splits:
        raise ValueError(f"Cannot make {n_splits} folds from {len(unique)} groups.")
    rng = np.random.default_rng(seed)
    fold_of_group, sizes = {}, np.zeros(n_splits, dtype=int)
    for g in rng.permutation(unique):
        k = int(np.argmin(sizes))
        fold_of_group[g] = k
        sizes[k] += int((groups == g).sum())
    return np.array([fold_of_group[g] for g in groups])


def nested_splits(groups: np.ndarray, k_outer: int, k_inner: int, seed: int) -> pd.DataFrame:
    r"""Nested grouped k-fold splits.

    The stations are split into k_outer test folds. For every outer fold k, the stations outside it are
    split again into k_inner validation folds. A group is never split, in the outer nor the inner folds.

    Arguments:
        groups:  (n,) group label of every station.
        k_outer: Number of outer (test) folds.
        k_inner: Number of inner (validation) folds.
        seed:    Seed of the outer split; outer fold k uses seed + 1 + k for its inner split.

    Returns:
        One row per station: station, group, outer (its test fold), and inner_<k> for every outer fold k, its
        validation fold when outer fold k is the test fold, or -1 if the station is in outer fold k.
    """
    outer = group_kfold(groups, k_outer, seed)
    splits = pd.DataFrame({"station": np.arange(len(groups)), "group": groups, "outer": outer})
    for k in range(k_outer):
        inner = np.full(len(groups), -1)
        train = outer != k
        inner[train] = group_kfold(groups[train], k_inner, seed + 1 + k)
        splits[f"inner_{k}"] = inner
    return splits


def split_indices(splits: pd.DataFrame, outer: int, inner: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Station indices (train, evaluation) of a split.

    Arguments:
        outer: The outer fold k.
        inner: A validation fold of outer fold k, or -1 for the outer split itself (train on all the stations
               outside outer fold k, evaluate on outer fold k).

    Returns:
        train and evaluation indices, disjoint.
    """
    if inner < 0:
        test = splits["outer"].values == outer
        return np.where(~test)[0], np.where(test)[0]
    fold = splits[f"inner_{outer}"].values
    return np.where((fold >= 0) & (fold != inner))[0], np.where(fold == inner)[0]
