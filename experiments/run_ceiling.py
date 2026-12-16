r"""Script to compute the noise ceiling: the best R^2 any model of the inputs could reach, per trait and output.

Stations sharing a cell of the HR run have the same inputs, so any model gives them the same prediction; their
spread is noise that no model can explain (benthic/evaluation.py, noise_ceiling). The groups are the cells of
the run, as in the cross-validation (run_gp_classifier.py). Traits are the blocks of the evaluation (effect
traits as shares, total_abundance on its own). The ceiling of a trait (r2_max) is the plain mean of the ceilings
of its modalities, as the R^2 of the cross-validation; r2_max_pooled sums the variances over the modalities.
Replicates usually share campaign, gear and lab, so the ceiling is optimistic. No training, a few minutes:
    sbatch python.sbatch experiments/run_ceiling.py   ->  ceiling_traits.csv, ceiling_outputs.csv
"""

import argparse
import numpy as np
import pandas as pd
import torch
import xarray as xr

# isort: split
from benthic.config import PATH_DATASET_COORDINATES, PATH_DATASET_TRAIN_VAL, PATH_RUN_FEATURES_TRAIN
from benthic.data.climate import run_station_features
from benthic.data.const import DATASET_OUTPUT_VARIABLES, MODEL_FEATURES
from benthic.data.dataset import input_groups
from benthic.data.tools import check_output_groups, from_zarr_to_numpy
from benthic.evaluation import noise_ceiling, trait_blocks

COLUMNS = ("sd_ratio", "r2_max", "r2_max_low", "r2_max_high")


def as_table(result: dict, names: list, label: str) -> pd.DataFrame:
    return pd.DataFrame({k: result[k] for k in COLUMNS}, index=pd.Index(names, name=label)).sort_values("r2_max")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Noise ceiling of every trait and output.")
    parser.add_argument("--output", "-o", type=str, default="ceiling", help="Prefix of the CSV tables.")
    parser.add_argument("--bootstrap", "-b", type=int, default=1000, help="Number of bootstrap resamples.")
    args = parser.parse_args()

    y = from_zarr_to_numpy(xr.open_zarr(PATH_DATASET_TRAIN_VAL), DATASET_OUTPUT_VARIABLES)
    check_output_groups(y)
    coords = torch.load(PATH_DATASET_COORDINATES, weights_only=True).numpy()
    _, _, cells = run_station_features(str(PATH_RUN_FEATURES_TRAIN), MODEL_FEATURES, coords)
    groups = input_groups(cells[:, None])

    # One ceiling per trait (modalities as a vector), from the blocks laid side by side
    blocks = trait_blocks(y)
    z = np.concatenate(list(blocks.values()), axis=1)
    edges = np.cumsum([0] + [b.shape[1] for b in blocks.values()])
    columns = {name: list(range(a, b)) for name, a, b in zip(blocks, edges[:-1], edges[1:])}
    per_trait = noise_ceiling(z, groups, blocks=columns, num_bootstrap=args.bootstrap)
    table_trait = as_table(per_trait, list(blocks), "trait").rename(columns=lambda c: c.replace("r2_max", "r2_max_pooled"))
    per_column = noise_ceiling(z, groups, num_bootstrap=args.bootstrap)
    for key in ("r2_max", "r2_max_low", "r2_max_high"):
        table_trait[key] = pd.Series({name: np.nanmean(per_column[key][cols]) for name, cols in columns.items()})
    table_trait = table_trait.sort_values("r2_max")

    # One ceiling per output column, as a diagnostic of which modality is noisy
    per_output = noise_ceiling(y, groups, num_bootstrap=args.bootstrap)
    table_output = as_table(per_output, DATASET_OUTPUT_VARIABLES, "output")

    print(f"{len(np.unique(groups))} cells; within-cell noise from {per_trait['num_groups']} cells with several stations "
          f"({per_trait['num_stations']} stations)\n")
    print("Per trait\n" + table_trait.round(2).to_string())
    print(f"\nMedian R^2 ceiling per trait: {table_trait['r2_max'].median():.2f}")
    print("\nPer output\n" + table_output.round(2).to_string())

    table_trait.to_csv(f"{args.output}_traits.csv")
    table_output.to_csv(f"{args.output}_outputs.csv")
