r"""Script to measure which inputs the fitted model relies on: permutation importance in the cross-validation.

Same data, folds and model as run_gp_classifier.py (3 x 5 grouped folds over the 193 stations, seed 1). In every
fold the model is fitted once; the validation stations are then predicted with their inputs as they are, and with
one input, or one group of inputs, permuted across the validation stations (--permutations times). A group is
permuted as a block (its columns keep their joint values), so correlated statistics of one variable leave together.

Importance = R2 with the true inputs - R2 with the permuted ones (positive = the model relies on the input). R2 is
computed per modality over the out-of-fold predictions of a repetition (effect traits as shares, abundance on its
linear scale), averaged over the permutations and the 3 repetitions; the R2 of a trait is the mean of its
modalities'. Predictions are the expected values (no noise of the data).

Unlike retraining without an input (the drop-out runs), nothing can make up for a permuted input, so correlated
inputs get larger importances; but permuting creates combinations of inputs that do not exist at the stations, so
part of the loss is the model extrapolating (Strobl et al. 2008; Hooker, Mentch & Zhou 2021).

Outputs: <output>_modalities.csv (one row per condition, permutation, repetition and modality) and two Markdown
tables, per trait and per modality, with the three largest positive importances of each row in bold, printed and
written to <output>_tables.md. Run on a compute node, e.g.:
    sbatch python.sbatch experiments/permutation_importance.py -o gpc_hr_cv_permutation
"""

import argparse
import numpy as np
import os
import pandas as pd
import torch
import xarray as xr

# isort: split
from benthic.config import PATH_DATASET_COORDINATES, PATH_DATASET_TRAIN_VAL, PATH_RUN_FEATURES_TRAIN
from benthic.data.climate import run_station_features
from benthic.data.const import (
    DATASET_OUTPUT_VARIABLES,
    MODEL_FEATURES,
    OUTPUT_EFFECT_GROUPS,
    OUTPUT_INDEPENDENT_VARIABLES,
    OUTPUT_PROPORTION_GROUPS,
)
from benthic.data.dataset import cv_splits, input_groups
from benthic.data.tools import check_output_groups, from_zarr_to_numpy
from benthic.evaluation import station_predictions
from benthic.model import fit_classifier, predict_classifier

GROUPS = {
    "temperature": ["votemper_mean", "votemper_min"],
    "oxygen": ["dox_mean", "dox_min", "dox_std"],
    "sCSED": ["sCSED_mean"],
    "light": ["par_mean"],
}
TRAITS = {
    **OUTPUT_PROPORTION_GROUPS,
    **{t: [f"{m}_share" for m in mods] for t, mods in OUTPUT_EFFECT_GROUPS.items()},
    **{v: [v] for v in OUTPUT_INDEPENDENT_VARIABLES},
    "total_abundance": ["total_abundance"],
}
SCORED = [o for outs in TRAITS.values() for o in outs]


def r2(frame: pd.DataFrame) -> float:
    return 1 - ((frame.observed - frame.predicted) ** 2).sum() / ((frame.observed - frame.observed.mean()) ** 2).sum()


def markdown(table: pd.DataFrame, columns: list, label: str) -> str:
    lines = [f"| {label} | R² | " + " | ".join(columns) + " |", "|---" * (len(columns) + 2) + "|"]
    for name, row in table.iterrows():
        top = row[columns][row[columns] > 0].nlargest(3).index
        cells = [f"**{row[c]:+.3f}**" if c in top else f"{row[c]:+.3f}" for c in columns]
        lines.append(f"| {name} | {row['R2']:.2f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Permutation importance of the inputs in the cross-validation.")
    parser.add_argument("--permutations", type=int, default=5, help="Permutations of every input or group, per fold.")
    parser.add_argument("--samples", type=int, default=200, help="Samples of the expected outputs per station.")
    parser.add_argument("--r_validation", type=int, default=3)
    parser.add_argument("--k_validation", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", "-o", type=str, required=True, help="Prefix of the outputs.")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    features = MODEL_FEATURES
    y = from_zarr_to_numpy(xr.open_zarr(PATH_DATASET_TRAIN_VAL), DATASET_OUTPUT_VARIABLES)
    check_output_groups(y)
    coords = torch.load(PATH_DATASET_COORDINATES, weights_only=True).numpy()
    X, _, cells = run_station_features(str(PATH_RUN_FEATURES_TRAIN), features, coords)
    splits = cv_splits(input_groups(cells[:, None]), args.r_validation, args.k_validation, seed=args.seed)

    conditions = {"none": []} | {g: cols for g, cols in GROUPS.items()} | {f: [f] for f in features}
    frames = []
    for k, (train, val) in enumerate(splits):
        fitted = fit_classifier(X[train], y[train])
        for name, cols in conditions.items():
            idx = [features.index(c) for c in cols]
            for p in range(1 if name == "none" else args.permutations):
                X_val = X[val].copy()
                if idx:
                    X_val[:, idx] = X_val[rng.permutation(len(val))][:, idx]
                samples = predict_classifier(fitted, X_val, args.samples, rng, noise=False)
                frame = station_predictions(samples, y[val], val, coords[val])
                frames.append(frame[frame.output.isin(SCORED)][["output", "observed", "predicted"]].assign(
                    condition=name, permutation=p, repetition=k // args.k_validation, fold=k))
        print(f"fold {k:2d} done", flush=True)

    data = pd.concat(frames, ignore_index=True)
    scores = data.groupby(["condition", "permutation", "repetition", "output"]).apply(r2, include_groups=False).rename("r2").reset_index()
    scores.to_csv(f"{args.output}_modalities.csv", index=False)

    mean = scores.groupby(["condition", "output"])["r2"].mean().unstack("condition")
    base = mean["none"]
    rows = [(f"{t} · {o.removesuffix('_share').removeprefix(t + '_')}" if o != t else t, o) for t, outs in TRAITS.items() for o in outs]

    tables = []
    for title, cols in (("GROUPS", list(GROUPS)), ("SINGLE INPUTS", features)):
        per_mod = pd.DataFrame({c: base - mean[c] for c in cols}).loc[[o for _, o in rows]]
        per_mod.insert(0, "R2", base.loc[[o for _, o in rows]])
        per_mod.index = [r for r, _ in rows]
        per_trait = pd.DataFrame({t: per_mod.loc[[r for r, o in rows if o in outs]].mean() for t, outs in TRAITS.items()}).T
        per_trait = per_trait.sort_values("R2", ascending=False)
        tables.append(f"## {title}, per trait\n\n" + markdown(per_trait, cols, "Trait"))
        tables.append(f"## {title}, per modality\n\n" + markdown(per_mod, cols, "Modality"))
    text = "\n\n".join(tables)
    open(f"{args.output}_tables.md", "w").write(text + "\n")
    print(text)
