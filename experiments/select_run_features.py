r"""Script to measure the redundancy and the year-to-year noise of the candidate inputs of the HR run (no training).

Reads the decadal features of ECE_hist (build_run_features.py) and measures, on the candidate
features (all of the file except --exclude):
    1. Spearman correlations at the stations (one row per cell of the run, so that stations sharing a
       cell do not weigh more), and over every wet cell shallower than --max_depth, to check that the
       pairs are not a peculiarity of the sampled places,
    2. how noisy every feature is: median year-to-year sigma at the stations divided by the spread of
       the feature across the stations (near 1: the year-to-year variability is as large as the
       differences between stations),
    3. a reduced set: features are dropped greedily until no pair has |rho| >= --threshold at the
       stations. Among the features of a too-strong pair, a non-mean statistic goes before a mean,
       then the most redundant one (highest mean |rho|) goes first; --keep features are never dropped.

Writes <output>_correlation.csv (stations) and <output>_kept.csv (the reduced set). This set was a first
candidate; the inputs of the model (MODEL_FEATURES of benthic/data/const.py) were then chosen by
cross-validation among the candidate sets (docs/HR_MODEL.md). Light; from the root of the repository:
    python experiments/select_run_features.py
"""

import argparse
import numpy as np
import pandas as pd
import torch
import xarray as xr

from scipy.stats import spearmanr

# isort: split
from benthic.config import PATH_DATASET_COORDINATES, PATH_RUN_FEATURES_TRAIN
from benthic.data.climate import read_run_features, run_station_features


def candidates(path: str, exclude: list) -> list:
    ds = xr.open_dataset(path)
    names = [v for v in ds.data_vars if v != "wet" and not v.endswith("_sigma")]
    return [f for f in names if f not in exclude]


def spearman(X: np.ndarray, names: list) -> pd.DataFrame:
    return pd.DataFrame(spearmanr(X).statistic, index=names, columns=names)


def prune(corr: pd.DataFrame, threshold: float, keep: list) -> tuple[list, list]:
    r"""Greedy pruning until no pair has |rho| >= threshold (see the module docstring for the order)."""
    kept, dropped = list(corr.columns), []
    while True:
        sub = corr.loc[kept, kept].abs().where(~np.eye(len(kept), dtype=bool))
        if sub.max().max() < threshold:
            return kept, dropped
        involved = [f for f in sub.columns[(sub >= threshold).any()] if f not in keep]
        if not involved:
            return kept, dropped
        redundancy = sub[involved].mean()
        not_mean = [f for f in involved if not f.endswith("_mean")]
        worst = redundancy[not_mean].idxmax() if not_mean else redundancy.idxmax()
        partner = sub[worst].idxmax()
        dropped.append((worst, partner, round(float(corr.loc[worst, partner]), 2)))
        kept.remove(worst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Correlations and noise of the candidate features of the HR run.")
    parser.add_argument("--features_file", default=str(PATH_RUN_FEATURES_TRAIN))
    parser.add_argument("--exclude", nargs="*", default=["dox_min", "par_min", "hypoxia_days"],
                        help="Not candidates: dox_min (replaced by hypoxia days), par_min (about 0 everywhere), "
                             "hypoxia_days (its log1p version is the candidate).")
    parser.add_argument("--keep", nargs="*", default=["hypoxia_days_log1p", "votemper_min"], help="Never dropped.")
    parser.add_argument("--threshold", "-t", type=float, default=0.8, help="|rho| above which a pair is redundant.")
    parser.add_argument("--max_depth", type=float, default=200, help="Cells of the grid check (m).")
    parser.add_argument("--output", "-o", default="run_features")
    args = parser.parse_args()

    names = candidates(args.features_file, args.exclude)
    coords = torch.load(PATH_DATASET_COORDINATES, weights_only=True).numpy()
    X, S, cells = run_station_features(args.features_file, names, coords)
    _, first = np.unique(cells, return_index=True)
    X_cells, S_cells = X[first], S[first]
    X_grid, _, _ = read_run_features(args.features_file, names, args.max_depth)
    print(f"{len(names)} candidate features, {len(X_cells)} station cells, {len(X_grid)} grid cells <= {args.max_depth:g} m\n")

    corr = spearman(X_cells, names)
    corr_grid = spearman(X_grid, names)

    # 1. Strongest pairs at the stations, with the same pair over the grid
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    pairs = pairs.reindex(pairs.abs().sort_values(ascending=False).index)
    strong = pairs[pairs.abs() >= args.threshold]
    table = pd.DataFrame({"rho_stations": strong, "rho_grid": [corr_grid.loc[a, b] for a, b in strong.index]})
    print(f"Pairs with |rho| >= {args.threshold} at the stations ({len(strong)}):")
    print(table.round(2).to_string() if len(strong) else "  none")

    # 2. Noise of every feature
    spread = X_cells.std(axis=0)
    noise = pd.DataFrame({
        "median_value": np.median(X_cells, axis=0),
        "median_sigma": np.median(S_cells, axis=0),
        "sigma/spread": np.median(S_cells, axis=0) / np.where(spread > 0, spread, np.nan),
    }, index=names)
    print("\nYear-to-year sigma at the stations, relative to the spread of the feature across the stations")
    print(noise.sort_values("sigma/spread").to_string(float_format=lambda v: f"{v:.3g}"))

    # 3. Reduced set
    kept, dropped = prune(corr, args.threshold, args.keep)
    print(f"\nGreedy pruning at |rho| >= {args.threshold} (never dropped: {', '.join(args.keep)}): keeps {len(kept)} of {len(names)}")
    for feature, partner, rho in dropped:
        print(f"  drop {feature:22s} (rho = {rho:+.2f} with {partner})")
    print("  keep " + " ".join(kept))
    remaining = corr.loc[kept, kept].abs().where(~np.eye(len(kept), dtype=bool)).max().max()
    print(f"  largest |rho| left: {remaining:.2f} at the stations, "
          f"{corr_grid.loc[kept, kept].abs().where(~np.eye(len(kept), dtype=bool)).max().max():.2f} over the grid")

    corr.to_csv(f"{args.output}_correlation.csv")
    pd.Series(kept, name="feature").to_csv(f"{args.output}_kept.csv", index=False)
    print(f"\nWritten {args.output}_correlation.csv, {args.output}_kept.csv")
