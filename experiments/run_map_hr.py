r"""Script to map the traits over the HR run with the classifier trained on its own present (ECE_hist).

Only the HR run is used (FOLDER_HR_RUNS): the classifier (frozen configuration CONFIG of run_map.py) is
fitted on all the stations with the decadal features of their nearest wet cell of ECE_hist
(build_run_features.py), then predicts every wet cell shallower than --max_depth:
    - --input = the training file (default): the present of the run only,
    - --input = the features of a future (e.g. ECE_ssp585_2090-2100.nc): present and future predicted
      jointly, and the change future - present with its 90% interval and probability of increase.
The bias of the run is in the training data as in the projections, so the raw futures are used.

With --input_sigma the classifier sees the year-to-year sigma of every input (expected kernel, see
run_gp_classifier.py), in training and at every cell (the sigma of its own period).

Outputs as run_map.py: mean and 90% interval of every output (expected composition, model uncertainty),
the extrapolation layers (n_outside_range, nn_distance_ratio, computed on the values), the inputs and
their sigmas (input_*, input_*_sigma), and present_* / change_* for a future.

Also written: mess (multivariate environmental similarity surface, Elith et al. 2010; negative where at least
one input is outside the range of the stations) and mess_variable (index in --features of the most dissimilar
input). With --propagate_sigma decadal (or yearly), a second file <output>_propagated_decadal.nc holds the
same maps with the uncertainty of the inputs propagated through the same fitted model (no retraining): the
inputs of every cell are drawn from N(x, (sigma / sqrt(11))^2), sigma the year-to-year std of its period,
independently for present and future. "decadal" asks whether the change would hold with another 11 years of
the same climate; "yearly" (full sigma) gives the spread over single years instead.

Run from the root of the repository (or with cluster/jobs/map_hr_job.sh), e.g.:
    python experiments/run_map_hr.py --input /gpfs/scratch/.../run_features/ECE_ssp585_2090-2100.nc \
        --features votemper_mean votemper_min dox_mean hypoxia_days_log1p --input_sigma -o HR_ECE_ssp585_2090-2100_sigma.nc
"""

import argparse
import numpy as np
import os
import time
import torch
import xarray as xr

from pathlib import Path

# isort: split
from benthic.config import FOLDER_MAPS, FOLDER_RUN_FEATURES, PATH_DATASET_COORDINATES, PATH_DATASET_TRAIN_VAL, PATH_RUN_FEATURES_TRAIN
from benthic.data.climate import read_run_features, run_station_features
from benthic.data.const import DATASET_OUTPUT_VARIABLES
from benthic.data.tools import check_output_groups, from_zarr_to_numpy
from benthic.diagnostics.plot_debug import plot_maps, plot_stations
from run_gp_classifier import fit_classifier
from run_map import CONFIG, extrapolation, predict_map, to_grid

YEARS = 11  # years of every period: the std of a decadal mean is sigma / sqrt(YEARS)


def mess(X_train: np.ndarray, X_map: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Multivariate environmental similarity surface (Elith, Kearney & Phillips 2010) and its most dissimilar input.

    For every input, with f the percentage of training values below the map value p:
        f = 0: 100 (p - min) / (max - min),   0 < f <= 50: 2 f,   50 < f < 100: 2 (100 - f),   f = 100: 100 (max - p) / (max - min).
    MESS is the minimum over the inputs: negative where at least one input is outside the range of the stations.

    Returns:
        mess (n,) and the index of the input reaching the minimum (n,).
    """
    low, high = X_train.min(axis=0), X_train.max(axis=0)
    span = np.where(high > low, high - low, 1.0)
    f = 100 * (X_train[None, :, :] < X_map[:, None, :]).mean(axis=1)
    similarity = np.where(f <= 50, 2 * f, 2 * (100 - f))
    similarity = np.where(f == 0, 100 * (X_map - low) / span, similarity)
    similarity = np.where(f == 100, 100 * (high - X_map) / span, similarity)
    return similarity.min(axis=1), similarity.argmin(axis=1).astype(np.int16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Map the traits over the HR run with the classifier trained on ECE_hist.")
    parser.add_argument("--train_run", type=str, default=str(PATH_RUN_FEATURES_TRAIN), help="Decadal features of the training period (ECE_hist).")
    parser.add_argument("--input", type=str, default=str(PATH_RUN_FEATURES_TRAIN), help="Decadal features to map (relative to FOLDER_RUN_FEATURES unless absolute).")
    parser.add_argument("--features", nargs="+", required=True, help="Input features (names of the features files).")
    parser.add_argument("--input_sigma", action="store_true", help="Classifier with the year-to-year sigma of the inputs.")
    parser.add_argument("--index_model", default="classifier", choices=["classifier", "gaussian", "beta"], help="Model of de, mi, ir, dep (see run_gp_classifier.py).")
    parser.add_argument("--propagate_sigma", default="none", choices=["none", "decadal", "yearly"],
                        help="Also write <output>_propagated_<choice>.nc, with the input uncertainty propagated through the same model: "
                             "inputs drawn from N(x, s^2), s = sigma / sqrt(11) (decadal: uncertainty of an 11-year mean) or sigma (yearly).")
    parser.add_argument("--input_draws", type=int, default=50, help="Draws of the inputs with --propagate_sigma (samples are split among them).")
    parser.add_argument("--propagate_chunk", type=int, default=100,
                        help="Cells predicted jointly with --propagate_sigma (smaller than --chunk: the joint sampling is repeated for every draw).")
    parser.add_argument("--max_depth", type=float, default=200, help="Cells deeper than this are not predicted (m).")
    parser.add_argument("--iterations", type=int, default=500, help="Adam steps on the ELBO.")
    parser.add_argument("--samples", type=int, default=500, help="Samples per cell for the summaries.")
    parser.add_argument("--chunk", type=int, default=500, help="Cells predicted jointly at once.")
    parser.add_argument("--plot", nargs="*", default=["total_abundance", "nn_distance_ratio"], help="Variables of the output to plot (PNG next to it).")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)), help="CPU threads of torch.")
    parser.add_argument("--output", "-o", type=str, required=True, help="Output NetCDF file, in FOLDER_MAPS unless the path is absolute.")
    args = parser.parse_args()
    args.__dict__.update(CONFIG)
    args.input = str(FOLDER_RUN_FEATURES / args.input)  # unchanged if already absolute
    args.output = str(FOLDER_MAPS / args.output)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    with_sigma = lambda X, S: np.concatenate([X, S], axis=1) if args.input_sigma else X

    # Training on all the stations, inputs of ECE_hist only
    y = from_zarr_to_numpy(xr.open_zarr(PATH_DATASET_TRAIN_VAL), DATASET_OUTPUT_VARIABLES)
    check_output_groups(y)
    coords = torch.load(PATH_DATASET_COORDINATES, weights_only=True).numpy()
    X, S, _ = run_station_features(args.train_run, args.features, coords)
    start = time.time()
    fitted = fit_classifier(with_sigma(X, S), y, args)
    print(f"Fitted on {len(X)} stations{' with input sigma' if args.input_sigma else ''} ({time.time() - start:.0f} s)")

    # Inputs of the map(s): present of the run, and the future if --input is one
    X_present, S_present, grid = read_run_features(args.train_run, args.features, args.max_depth)
    projection = Path(args.input).resolve() != Path(args.train_run).resolve()
    X_maps, values, sigmas = [with_sigma(X_present, S_present)], X_present, S_present
    if projection:
        values, sigmas, grid_future = read_run_features(args.input, args.features, args.max_depth)
        if not np.array_equal(grid_future[2], grid[2]):
            raise ValueError(f"{args.input} and {args.train_run} do not have the same wet cells")
        X_maps.append(with_sigma(values, sigmas))
        print("Mean of the inputs over the cells (present -> future), and of their sigmas:")
        for j, f in enumerate(args.features):
            print(f"  {f:20s} {X_present[:, j].mean():12.4g} -> {values[:, j].mean():12.4g}    sigma {S_present[:, j].mean():10.3g} -> {sigmas[:, j].mean():10.3g}")
    mode = f"HR run, trained on ECE_hist, {'present and future' if projection else 'present'}{', input sigma' if args.input_sigma else ''}"
    print(f"{mode}: {len(values)} wet cells shallower than {args.max_depth:g} m")

    # Extrapolation layers (on the values): those of run_map.py plus MESS and its most dissimilar input
    layers = extrapolation(X, values, fitted["stats_X"])
    layers["mess"], layers["mess_variable"] = mess(X, values)
    sd_years = {"decadal": np.sqrt(YEARS), "yearly": 1.0}

    def write(results: list, change: dict, path: str, propagate: str):
        data = {}
        data.update(to_grid(results[-1], grid))
        data.update(to_grid(layers, grid))
        data.update(to_grid({f: values[:, j] for j, f in enumerate(args.features)}, grid, prefix="input_"))
        data.update(to_grid({f"{f}_sigma": sigmas[:, j] for j, f in enumerate(args.features)}, grid, prefix="input_"))
        if change:
            data.update(to_grid(results[0], grid, prefix="present_"))
            data.update(to_grid(change, grid, prefix="change_"))
        out = xr.Dataset(data, coords={"lat": (("y", "x"), grid[0]), "lon": (("y", "x"), grid[1])})
        out["mess_variable"].attrs["flag_meanings"] = " ".join(f"{j}={f}" for j, f in enumerate(args.features))
        out.attrs.update(
            mode=mode,
            input=args.input,
            train_run=args.train_run,
            input_sigma=int(args.input_sigma),
            index_model=args.index_model,
            propagate_sigma=propagate,
            input_draws=args.input_draws if propagate != "none" else 0,
            max_depth=args.max_depth,
            features=" ".join(args.features),
            description="Mean and 5-95% quantiles of the expected outputs (model uncertainty, without noise between stations)"
                        + ("" if propagate == "none" else
                           f", with the input uncertainty propagated: inputs drawn from N(x, (sigma / {sd_years[propagate]:.3g})^2) "
                           "with sigma the year-to-year std of the period, independently for present and future") + ".",
        )
        out.to_netcdf(path)
        print(f"Written {path}")
        for name in args.plot:
            if name in out:
                fig = plot_maps(out.lat.values, out.lon.values, out[name].values, name)  # no bathymetry: only the run's own fields
                plot_stations(fig.axes[0], coords)
                fig.savefig(f"{Path(path).with_suffix('')}_{name}.png", dpi=150, bbox_inches="tight")

    # Prediction: model uncertainty only
    start = time.time()
    results, change = predict_map(fitted, X_maps, args, rng)
    print(f"Predicted ({time.time() - start:.0f} s)")
    write(results, change, args.output, "none")

    # Optionally, the same with the uncertainty of the inputs propagated through the same fitted model
    if args.propagate_sigma != "none":
        noise_sd = [S_present / sd_years[args.propagate_sigma]] + ([sigmas / sd_years[args.propagate_sigma]] if projection else [])
        nonnegative = X.min(axis=0) >= 0  # inputs that are never negative at the stations stay >= 0
        clip = lambda V: np.where(nonnegative, np.maximum(V, 0), V)
        start = time.time()
        args_propagate = argparse.Namespace(**{**vars(args), "chunk": args.propagate_chunk})
        results, change = predict_map(fitted, X_maps, args_propagate, rng, noise_sd=noise_sd, clip=clip)
        print(f"Predicted with the input uncertainty ({args.propagate_sigma}, {args.input_draws} draws; {time.time() - start:.0f} s)")
        write(results, change, str(Path(args.output).with_suffix("")) + f"_propagated_{args.propagate_sigma}.nc", args.propagate_sigma)
