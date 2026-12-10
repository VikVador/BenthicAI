r"""Script to map the traits over the HR run with the model trained on its own present (ECE_hist).

The model (benthic/model.py) is fitted on all the stations, with the decadal features of their nearest wet
cell of ECE_hist (build_run_features.py), then predicts every wet cell shallower than --max_depth:
    - --input = the training file (default): the present of the run,
    - --input = the features of a future (e.g. ECE_ssp585_2090-2100.nc): present and future predicted
      jointly, and the change future - present with its 90% interval and probability of increase.
The run's bias is in the training data as in the projections, so the futures are used as they are.

Layers of every map (benthic/maps.py): mean and 90% interval of every output (expected values: uncertainty
of the model), effect traits as shares, total_abundance; present_* and change_* for a future; the
extrapolation layers n_outside_range, nn_distance_ratio, mess (multivariate environmental similarity surface,
Elith et al. 2010; negative where at least one input is outside the range of the stations) and mess_variable
(index in --features of the most dissimilar input); the inputs and their year-to-year sigma (input_*).

--propagate_sigma decadal also writes <output>_propagated_decadal.nc: the same maps with the uncertainty of the
inputs propagated through the same fitted model (no retraining). The inputs of every cell are drawn
--input_draws times from N(x, (sigma / sqrt(11))^2), sigma the year-to-year std of its period, independently for
present and future: would the change hold with another 11 years of the same climate? ("yearly", the full sigma,
gives the spread over single years instead.)

--delta_only (sensitivity test, a future only): only the listed variables (e.g. votemper, dox: all their
features) or single features (e.g. votemper_min) take their future value; all the other inputs stay at their
present value. Comparing such maps with the full projection attributes the change to its drivers.

Run on a compute node (cluster/jobs/launch.sh STAGE=maps), e.g.:
    python experiments/run_map.py --input ECE_ssp585_2090-2100.nc --propagate_sigma decadal -o HR_ECE_ssp585_2090-2100_final.nc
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
from benthic.data.const import DATASET_OUTPUT_VARIABLES, MODEL_FEATURES
from benthic.data.tools import check_output_groups, from_zarr_to_numpy
from benthic.maps import extrapolation, mess, predict_map, to_grid
from benthic.model import CONFIG, fit_classifier
from benthic.plots import plot_maps, plot_stations

YEARS = 11  # years of every period: the std of a decadal mean is sigma / sqrt(YEARS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Map the traits over the HR run with the model trained on ECE_hist.")
    parser.add_argument("--input", type=str, default=str(PATH_RUN_FEATURES_TRAIN), help="Decadal features to map (relative to FOLDER_RUN_FEATURES unless absolute).")
    parser.add_argument("--features", nargs="+", default=MODEL_FEATURES, help="Input features (default MODEL_FEATURES).")
    parser.add_argument("--delta_only", nargs="+", default=None, help="Sensitivity test: only these variables or features take their future value.")
    parser.add_argument("--propagate_sigma", default="none", choices=["none", "decadal", "yearly"],
                        help="Also write <output>_propagated_<choice>.nc, with the input uncertainty propagated through the same model.")
    parser.add_argument("--input_draws", type=int, default=50, help="Draws of the inputs with --propagate_sigma (samples are split among them).")
    parser.add_argument("--propagate_chunk", type=int, default=100, help="Cells predicted jointly with --propagate_sigma.")
    parser.add_argument("--max_depth", type=float, default=200, help="Cells deeper than this are not predicted (m).")
    parser.add_argument("--iterations", type=int, default=CONFIG["iterations"], help="Adam steps on the ELBO.")
    parser.add_argument("--samples", type=int, default=500, help="Samples per cell for the summaries.")
    parser.add_argument("--chunk", type=int, default=500, help="Cells predicted jointly at once.")
    parser.add_argument("--plot", nargs="*", default=["total_abundance", "nn_distance_ratio"], help="Variables of the output to plot (PNG next to it).")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)), help="CPU threads of torch.")
    parser.add_argument("--output", "-o", type=str, required=True, help="Output NetCDF file, in FOLDER_MAPS unless the path is absolute.")
    args = parser.parse_args()
    train_run = str(PATH_RUN_FEATURES_TRAIN)
    args.input = str(FOLDER_RUN_FEATURES / args.input)  # unchanged if already absolute
    args.output = str(FOLDER_MAPS / args.output)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # Training on all the stations, inputs of ECE_hist only
    y = from_zarr_to_numpy(xr.open_zarr(PATH_DATASET_TRAIN_VAL), DATASET_OUTPUT_VARIABLES)
    check_output_groups(y)
    coords = torch.load(PATH_DATASET_COORDINATES, weights_only=True).numpy()
    X, _, _ = run_station_features(train_run, args.features, coords)
    start = time.time()
    fitted = fit_classifier(X, y, iterations=args.iterations)
    print(f"Fitted on {len(X)} stations ({time.time() - start:.0f} s)")

    # Inputs of the map(s): present of the run, and the future if --input is one
    X_present, S_present, grid = read_run_features(train_run, args.features, args.max_depth)
    projection = Path(args.input).resolve() != Path(train_run).resolve()
    X_maps, values, sigmas = [X_present], X_present, S_present
    mode = f"HR run, trained on ECE_hist, {'present and future' if projection else 'present'}"
    if projection:
        values, sigmas, grid_future = read_run_features(args.input, args.features, args.max_depth)
        if not np.array_equal(grid_future[2], grid[2]):
            raise ValueError(f"{args.input} and {train_run} do not have the same wet cells")
        if args.delta_only:
            # Sensitivity test: only the chosen inputs change, all the others stay at their present value
            changed = [j for j, f in enumerate(args.features) if f in args.delta_only or f.rsplit("_", 1)[0] in args.delta_only]
            if not changed:
                raise ValueError(f"--delta_only {args.delta_only} matches none of the features {args.features}")
            kept = [j for j in range(len(args.features)) if j not in changed]
            values, sigmas = values.copy(), sigmas.copy()
            values[:, kept], sigmas[:, kept] = X_present[:, kept], S_present[:, kept]
            mode += f", only {' '.join(args.features[j] for j in changed)} changed"
        X_maps.append(values)
        print("Mean of the inputs over the cells (present -> future), and of their sigmas:")
        for j, f in enumerate(args.features):
            print(f"  {f:20s} {X_present[:, j].mean():12.4g} -> {values[:, j].mean():12.4g}    sigma {S_present[:, j].mean():10.3g} -> {sigmas[:, j].mean():10.3g}")
    elif args.delta_only:
        raise ValueError("--delta_only needs a future --input")
    print(f"{mode}: {len(values)} wet cells shallower than {args.max_depth:g} m")

    # Extrapolation layers (of the mapped inputs)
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
            train_run=train_run,
            delta_only=" ".join(args.delta_only or []),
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
                fig = plot_maps(out.lat.values, out.lon.values, out[name].values, name)
                plot_stations(fig.axes[0], coords)
                fig.savefig(f"{Path(path).with_suffix('')}_{name}.png", dpi=150, bbox_inches="tight")

    # Prediction: model uncertainty only
    start = time.time()
    results, change = predict_map(fitted, X_maps, args.samples, args.chunk, rng)
    print(f"Predicted ({time.time() - start:.0f} s)")
    write(results, change, args.output, "none")

    # Optionally, the same with the uncertainty of the inputs propagated through the same fitted model
    if args.propagate_sigma != "none":
        noise_sd = [S_present / sd_years[args.propagate_sigma]] + ([sigmas / sd_years[args.propagate_sigma]] if projection else [])
        nonnegative = X.min(axis=0) >= 0  # inputs that are never negative at the stations stay >= 0
        clip = lambda V: np.where(nonnegative, np.maximum(V, 0), V)
        start = time.time()
        results, change = predict_map(fitted, X_maps, args.samples, args.propagate_chunk, rng, noise_sd=noise_sd, input_draws=args.input_draws, clip=clip)
        print(f"Predicted with the input uncertainty ({args.propagate_sigma}, {args.input_draws} draws; {time.time() - start:.0f} s)")
        write(results, change, str(Path(args.output).with_suffix("")) + f"_propagated_{args.propagate_sigma}.nc", args.propagate_sigma)
