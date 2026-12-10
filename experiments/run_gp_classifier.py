r"""Script to evaluate the trait model (benthic/model.py) by grouped cross-validation, next to the sklearn GP.

The inputs of a station are the decadal features of its nearest wet cell of the HR run's present (ECE_hist,
2008-2018; experiments/build_run_features.py); only the outputs come from the station dataset. Stations of
the same cell form a group and always stay in the same fold.

Splits (seed 1, benthic/data/dataset.py): 10 outer test folds; on the stations outside test fold 0,
--r_validation repetitions of --k_validation folds (3 x 5 = 15 validation folds by default):
    - default: cross-validation on the 15 validation folds; test fold 0 is not used,
    - --test: the frozen model is trained on all the stations outside a test fold and evaluated on it, for
      every fold of --test_folds (default all 10, so that every station is predicted once). Test fold 0 was
      never used to choose the model; the others were, inside the cross-validation.

Metrics (benthic/evaluation.py): R^2 per output and per trait, coverage and width of the 90% interval, CRPS,
on the validation (or test) stations pooled per repetition, then averaged over the repetitions; R^2 on the
training stations next to it (a large gap means the training stations are learned by heart).

--shuffle shuffles whole output rows across stations: R^2 should drop to about 0, and the training R^2 says
how much pure noise a model can fit.

Outputs (prefix -o):
    <name>_outputs.csv, <name>_traits.csv               pooled metrics per output / trait and repetition,
    <name>_train_outputs.csv, <name>_train_traits.csv   the same on the training stations, per fold,
    <name>_fold_traits.csv                              per fold and trait: R^2 on validation and training,
    <name>_diagnostics.csv                              per fold and trait: dispersion N, Beta precision, loss,
    <name>_lengthscales.csv                             per fold, trait and input: fitted lengthscale,
    <name>_folds.csv                                    seconds per fold and model,
    <name>_predictions.csv                              out-of-fold prediction of every station and output.

Run on a compute node (cluster/jobs/launch.sh STAGE=cv), e.g.:
    python experiments/run_gp_classifier.py -o gpc_hr_final
"""

import argparse
import numpy as np
import os
import pandas as pd
import time
import torch
import xarray as xr

from pathlib import Path

# isort: split
from benthic.config import PATH_DATASET_COORDINATES, PATH_DATASET_TRAIN_VAL, PATH_RUN_FEATURES_TRAIN
from benthic.data.climate import run_station_features
from benthic.data.const import DATASET_OUTPUT_VARIABLES, MODEL_FEATURES
from benthic.data.dataset import get_datasets, input_groups
from benthic.data.tools import check_output_groups, from_zarr_to_numpy
from benthic.evaluation import evaluate, pooled_metrics, station_predictions
from benthic.model import CONFIG, OUTPUT_TRAIT, fit_classifier, fit_predict_sklearn, predict_classifier

MODELS = ("sklearn", "classifier")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grouped cross-validation of the trait model.")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--features", nargs="+", default=MODEL_FEATURES, help="Input features (default MODEL_FEATURES).")
    parser.add_argument("--train_run", type=str, default=str(PATH_RUN_FEATURES_TRAIN), help="Decadal features of the training period (ECE_hist).")
    parser.add_argument("--iterations", type=int, default=CONFIG["iterations"], help="Adam steps on the ELBO.")
    parser.add_argument("--samples", type=int, default=1000, help="Predictive samples per station.")
    parser.add_argument("--test", action="store_true", help="Evaluate on the outer test folds (frozen model) instead of the validation folds.")
    parser.add_argument("--test_folds", type=int, nargs="+", default=None, help="With --test: the test folds (default all).")
    parser.add_argument("--r_validation", type=int, default=3)
    parser.add_argument("--k_validation", type=int, default=5)
    parser.add_argument("--k_test", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1, help="Seed of the splits and of the sampling.")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle the outputs across stations (sanity check, R^2 should drop to about 0).")
    parser.add_argument("--ceiling", type=str, default="ceiling_traits.csv", help="Per-trait noise ceiling (run_ceiling.py), printed next to the R^2.")
    parser.add_argument("--output", "-o", type=str, required=True, help="Prefix of the CSV outputs.")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)), help="CPU threads of torch.")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # Outputs from the stations, inputs from the nearest wet cell of the run; folds grouped by cell
    y = from_zarr_to_numpy(xr.open_zarr(PATH_DATASET_TRAIN_VAL), DATASET_OUTPUT_VARIABLES)
    check_output_groups(y)
    coords = torch.load(PATH_DATASET_COORDINATES, weights_only=True).numpy()
    X, _, cells = run_station_features(args.train_run, args.features, coords)
    groups = input_groups(cells[:, None])
    print(f"{len(np.unique(groups))} groups of stations (cells of the run)\n")

    if args.shuffle:
        y = y[rng.permutation(len(y))]
        print("Outputs shuffled across stations: R^2 should be about 0.\n")

    split = dict(groups=groups, r_validation=args.r_validation, k_validation=args.k_validation, k_test=args.k_test,
                 seed_validation=args.seed, seed_test=args.seed)
    X_train, y_train, X_val, y_val, X_test, y_test, _, coords_val, coords_test = get_datasets(X, y, **split)
    # Same split of the station indices (folds depend only on the groups and seeds), to save predictions per station
    _, _, idx_val, _, idx_test, _, _, _, _ = get_datasets(np.arange(len(X))[:, None], y, **split)
    idx_val, idx_test = [i[:, 0] for i in idx_val], [i[:, 0] for i in idx_test]
    fold_ids = list(range(len(X_train)))

    if args.test:
        # Every test fold in turn, the model trained on all the other folds; pooled as one repetition
        fold_ids = args.test_folds if args.test_folds is not None else list(range(args.k_test))
        X_train = [np.concatenate([X_test[j] for j in range(args.k_test) if j != k]) for k in fold_ids]
        y_train = [np.concatenate([y_test[j] for j in range(args.k_test) if j != k]) for k in fold_ids]
        X_val, y_val = [X_test[k] for k in fold_ids], [y_test[k] for k in fold_ids]
        idx_val, coords_val = [idx_test[k] for k in fold_ids], [coords_test[k] for k in fold_ids]
        args.r_validation, args.k_validation = 1, len(fold_ids)
        print(f"TEST: test folds {fold_ids} ({', '.join(str(len(v)) for v in X_val)} stations), each predicted by a model trained on the others\n")

    d = len(args.features)
    print(f"{len(X)} stations, {d} inputs, {len(DATASET_OUTPUT_VARIABLES)} outputs")
    print(f"{len(X_train)} folds ({args.r_validation} x {args.k_validation}), models: {', '.join(args.models)}\n")

    results = {m: [] for m in args.models}
    fold_rows, diagnostics, lengthscale_rows, fold_traits, train_outputs, train_traits, predictions = [], [], [], [], [], [], []

    for k, fold in enumerate(fold_ids):
        # Predicting the validation and the training stations at once, the latter to measure memorization
        X_pred, n_val = np.concatenate([X_val[k], X_train[k]]), len(X_val[k])

        for name in args.models:
            start = time.time()
            if name == "sklearn":
                samples = fit_predict_sklearn(X_train[k], y_train[k], X_pred, args.samples, rng)
            else:
                fitted = fit_classifier(X_train[k], y_train[k], iterations=args.iterations)
                samples = predict_classifier(fitted, X_pred, args.samples, rng)
                for row in fitted["rows"]:
                    lengthscale_rows += [{"fold": fold, "trait": row["trait"], "feature": f, "lengthscale": float(ls)}
                                         for f, ls in zip(args.features, row.pop("lengthscales"))]
                    diagnostics.append({"fold": fold, **row})

            results[name].append(evaluate(samples[:, :n_val], y_val[k]))
            repetition = k // args.k_validation
            predictions.append(station_predictions(samples[:, :n_val], y_val[k], idx_val[k], coords_val[k]).assign(model=name, repetition=repetition, fold=fold))
            outputs, traits = pooled_metrics([evaluate(samples[:, n_val:], y_train[k])])
            train_outputs.append(outputs.assign(model=name, fold=fold).reset_index())
            train_traits.append(traits.assign(model=name, fold=fold).reset_index())
            _, val_traits = pooled_metrics([results[name][-1]])
            fold_traits.append(pd.DataFrame({"model": name, "fold": fold, "trait": val_traits.index,
                                             "r2_val": val_traits["r2"].values, "r2_train": traits.loc[val_traits.index, "r2"].values}))

            fold_rows.append({"model": name, "fold": fold, "seconds": time.time() - start})
            print(f"fold {fold:2d}  {name:10s}  ({time.time() - start:.0f} s)", flush=True)

    # Pooling the validation folds of every repetition, so each station is predicted once
    tables_outputs, tables_traits = [], []
    for name, folds in results.items():
        for r in range(args.r_validation):
            outputs, traits = pooled_metrics(folds[r * args.k_validation : (r + 1) * args.k_validation])
            tables_outputs.append(outputs.assign(model=name, repetition=r).reset_index())
            tables_traits.append(traits.assign(model=name, repetition=r).reset_index())

    outputs = pd.concat(tables_outputs, ignore_index=True)
    traits = pd.concat(tables_traits, ignore_index=True)
    train_outputs = pd.concat(train_outputs, ignore_index=True)
    train_traits = pd.concat(train_traits, ignore_index=True)
    folds = pd.DataFrame(fold_rows)
    diagnostics = pd.DataFrame(diagnostics)

    outputs.to_csv(f"{args.output}_outputs.csv", index=False)
    traits.to_csv(f"{args.output}_traits.csv", index=False)
    train_outputs.to_csv(f"{args.output}_train_outputs.csv", index=False)
    train_traits.to_csv(f"{args.output}_train_traits.csv", index=False)
    pd.concat(fold_traits, ignore_index=True).to_csv(f"{args.output}_fold_traits.csv", index=False)
    folds.to_csv(f"{args.output}_folds.csv", index=False)
    diagnostics.to_csv(f"{args.output}_diagnostics.csv", index=False)
    pd.DataFrame(lengthscale_rows).to_csv(f"{args.output}_lengthscales.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(f"{args.output}_predictions.csv", index=False)

    # Summary: per-trait R^2 (mean over repetitions) next to the ceiling and the dispersion
    pd.set_option("display.width", 250)
    summary = traits.pivot_table(index="trait", columns="model", values="r2", aggfunc="mean")[args.models]
    if Path(args.ceiling).exists():
        summary.insert(0, "ceiling", pd.read_csv(args.ceiling, index_col="trait")["r2_max"])
    if {"sklearn", "classifier"} <= set(args.models):
        wins = traits.pivot_table(index=["trait", "repetition"], columns="model", values="r2")
        summary["clf - skl"] = summary["classifier"] - summary["sklearn"]
        summary["clf wins"] = (wins["classifier"] > wins["sklearn"]).groupby("trait").sum().astype(str) + f"/{args.r_validation}"
    if not diagnostics.empty:
        summary["N"] = diagnostics.groupby("trait")["num_trials"].median()
    print("\nPer-trait R^2 (mean over repetitions; N = median estimated dispersion)")
    print(summary.sort_values(args.models[-1]).round(3).to_string())

    # Memorization: training R^2 (mean over folds) next to validation R^2
    val_r2 = traits.groupby(["trait", "model"])["r2"].mean().unstack()[args.models]
    train_r2 = train_traits.groupby(["trait", "model"])["r2"].mean().unstack()[args.models]
    memorization = pd.concat({"val": val_r2, "train": train_r2, "gap": train_r2 - val_r2}, axis=1).swaplevel(axis=1)
    memorization = memorization[[(m, c) for m in args.models for c in ("val", "train", "gap")]]
    print("\nPer-trait R^2, evaluation vs training (a large gap means the training stations are learned by heart)")
    print(memorization.sort_values((args.models[-1], "val")).round(3).to_string())

    # Uncertainty: 90% interval width relative to the spread of the data, and its coverage
    by_trait = outputs.assign(trait=outputs["output"].map(OUTPUT_TRAIT))
    uncertainty = by_trait.groupby(["trait", "model"])[["width90_norm", "coverage90"]].mean().unstack()
    uncertainty = uncertainty.swaplevel(axis=1)[[(m, c) for m in args.models for c in ("width90_norm", "coverage90")]]
    print("\nPer-trait uncertainty: 90% interval width / std of the data, and coverage (target 0.90)")
    print(uncertainty.round(3).to_string())

    overall = outputs.groupby("model")[["r2", "coverage90", "width90_norm", "crps_norm"]].mean()
    overall.insert(1, "r2_median", outputs.groupby("model")["r2"].median())
    overall.insert(2, "r2_train_median", train_outputs.groupby("model")["r2"].median())
    overall["seconds/fold"] = folds.groupby("model")["seconds"].mean()
    print("\nOver outputs (coverage target 0.90, narrower width at the same coverage is better, lower CRPS is better)")
    print(overall.loc[args.models].round(3).to_string())
