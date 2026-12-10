r"""Script to summarize the projected maps of run_map.py (FOLDER_MAPS/*.nc with change_* variables).

For every map and trait, over the bottom cells:
    - the mean change of every modality (future - present),
    - the share of cells with a confident increase or decrease (probability of increase > 0.9 or < 0.1),
    - the share of cells where the future inputs leave the range of the stations,
    - Schoener's D between the present and the future map of every output (Schoener 1968; Warren et al. 2008):
      D = 1 - 1/2 sum_i |p_i - q_i|, with p and q the two maps normalized to sum 1 over the cells. 1 = the same
      spatial pattern (whatever the overall level), 0 = no overlap. It tells whether a modality moves in space,
      while "change" tells whether it changes in level,
    - with a MESS layer (run_map_hr.py): the share of cells with MESS < 0 (an input outside the station range)
      and the input most often the most dissimilar there.
"""

import argparse
import glob
import numpy as np
import pandas as pd
import xarray as xr

from pathlib import Path

# isort: split
from benthic.config import FOLDER_MAPS
from run_gp_classifier import TRAIT_OUTPUTS


def schoener_d(a: np.ndarray, b: np.ndarray) -> float:
    r"""Schoener's D between two non-negative maps (normalized to sum 1)."""
    a, b = np.clip(a, 0, None), np.clip(b, 0, None)
    if a.sum() == 0 or b.sum() == 0:
        return np.nan
    return 1 - 0.5 * np.abs(a / a.sum() - b / b.sum()).sum()


def summarize_map(path: str, confidence: float) -> tuple[pd.DataFrame, dict]:
    r"""One row per output of the map, and the extrapolation statistics."""
    ds = xr.open_dataset(path)
    cells = np.isfinite(ds["total_abundance"].values)
    rows = []
    for trait, outputs in {**TRAIT_OUTPUTS, "total_abundance": ["total_abundance"]}.items():
        for output in outputs:
            name = f"{output}_share" if f"change_{output}_share" in ds else output
            change = ds[f"change_{name}"].values[cells]
            p = ds[f"change_{name}_p_increase"].values[cells]
            present = ds[f"present_{name}"].values[cells]
            future = ds[name].values[cells]
            rows.append({
                "trait": trait,
                "output": name,
                "present": present.mean(),
                "change": change.mean(),
                "relative_change": change.mean() / present.mean(),
                "up": (p > confidence).mean(),
                "down": (p < 1 - confidence).mean(),
                "schoener_d": schoener_d(present, future),
            })
    outside = ds["n_outside_range"].values[cells]
    extrapolation = {"cells": int(cells.sum()), "inside_range": (outside == 0).mean(), "nn_ratio_median": np.median(ds["nn_distance_ratio"].values[cells])}
    if "mess" in ds:
        negative = ds["mess"].values[cells] < 0
        extrapolation["mess_negative"] = negative.mean()
        if negative.any():
            features = ds.attrs["features"].split()
            index = np.bincount(ds["mess_variable"].values[cells][negative].astype(int), minlength=len(features))
            extrapolation["mess_main_variable"] = f"{features[index.argmax()]} ({index.max() / negative.sum():.0%})"
    return pd.DataFrame(rows), extrapolation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize the projected maps.")
    parser.add_argument("--maps", nargs="+", default=sorted(glob.glob(f"{FOLDER_MAPS}/*_raw.nc") + glob.glob(f"{FOLDER_MAPS}/*_delta_*.nc")))
    parser.add_argument("--confidence", type=float, default=0.9, help="Probability of increase above which a change is confident.")
    parser.add_argument("--output", "-o", type=str, default=str(FOLDER_MAPS / "projections_summary.csv"))
    args = parser.parse_args()

    tables, extrapolations = [], {}
    for path in args.maps:
        table, extrapolations[Path(path).stem] = summarize_map(path, args.confidence)
        tables.append(table.assign(map=Path(path).stem))
    summary = pd.concat(tables, ignore_index=True)
    summary.to_csv(args.output, index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print("Cells and extrapolation (share of cells with every input inside the range of the stations)")
    print(pd.DataFrame(extrapolations).T.infer_objects().round(2).to_string())

    # For every trait, the modality with the largest mean change, per map
    largest = summary.loc[summary.groupby(["map", "trait"])["change"].apply(lambda c: c.abs().idxmax())]
    for column, title in (("change", "mean change"), ("up", "share of cells with a confident increase"), ("down", "share of cells with a confident decrease"),
                          ("schoener_d", "Schoener's D, present vs future (1 = same spatial pattern)")):
        print(f"\nModality with the largest change per trait: {title}")
        table = largest.pivot_table(index=["trait", "output"], columns="map", values=column, aggfunc="first")
        print(table.round(3).to_string())
    print(f"\nWritten {args.output}")
