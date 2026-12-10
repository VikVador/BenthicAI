r"""Script to map the traits with the frozen GP classifier, in the present or in a climate projection.

The classifier (run_gp_classifier.py, --share_kernel trait --priors --outputscale_prior_type
exponential) is fitted once on all the stations, then predicts every bottom cell of a grid:
    - present: the training-format grid (--input test.zarr, the hindcast climatology 2008-2018),
    - projection: a daily climatology of a climate run (--input clim_dayofyear_*.nc), with
        * raw inputs (default): the features of the projection itself,
        * --present clim_dayofyear_<present>.nc of the same run: delta method, the features of the
          hindcast plus the change of the run (future - present), which removes the bias of the run.
      For a projection, the hindcast is also predicted on the same grid (nearest cell) and the
      change future - present is stored.

botfluxPOC of the climate runs has another sign and magnitude than the hindcast (negative, about
20 times larger), so it cannot be used as is. --poc chooses what to do with it:
    - present (default): kept at its hindcast value, no change of POC flux,
    - ratio:   hindcast * future / present of the run (relative change; needs --present),
    - raw:     the value of the run, out of the training range almost everywhere.

Maps of the HR run with the classifier trained on its own present (ECE_hist): see run_map_hr.py.

Sensitivity test (--delta_only): only the listed variables (votemper, dox, vosaline, sCSED, par,
botfluxPOC) or single features (e.g. votemper_min) take their projected value; every other input
stays at its present value. Comparing these maps with the full projection attributes the change
to its drivers (see cluster/jobs/launch_sensitivity.sh).

Every output is stored with its mean and 90% interval (5% and 95% quantiles). The intervals are
those of the expected composition (uncertainty of the model, without the noise between stations),
so the change has a meaningful interval and probability of increase (present and future are
sampled jointly). Effect groups are also stored as shares, and the total abundance separately.

The extrapolation layers say where the inputs leave the training data:
    - n_outside_range: number of features outside the range [min, max] of the stations,
    - nn_distance_ratio: distance (standardized inputs) to the nearest station, divided by the
      median distance between a station and its nearest neighbour; well above 1 = extrapolation.
"""

import argparse
import numpy as np
import os
import time
import torch
import xarray as xr

from pathlib import Path
from scipy.spatial import cKDTree

# isort: split
from benthic.config import FOLDER_MAPS, PATH_DATASET_TEST, PATH_DATASET_TRAIN_VAL, PATH_MODEL_BATHYMETRY
from benthic.data.climate import (
    STATIC_FEATURES,
    nearest,
    projection_features,
    split_feature,
)
from benthic.data.const import (
    DATASET_INPUT_FEATURES,
    DATASET_INPUT_VARIABLES,
    DATASET_OUTPUT_VARIABLES,
    OUTPUT_EFFECT_GROUPS,
)
from benthic.data.tools import (
    check_output_groups,
    extract_temporal_statistics,
    from_zarr_to_numpy,
    input_feature_names,
    select_features,
)
from benthic.diagnostics.plot_debug import plot_maps
from run_gp_classifier import fit_classifier, predict_classifier

# Frozen configuration of the classifier
CONFIG = dict(
    kernel="rbf",
    share_kernel="trait",
    priors=True,
    lengthscale_prior=0,
    outputscale_prior=1.0,
    outputscale_prior_type="exponential",
    prior_width=0.5,
    abundance_likelihood="gaussian",
    nugget=False,
    nugget_init=0.5,
    trials=0,
    max_trials=1000,
    lr=0.05,
    mc_samples=16,
    log_every=10,
    wandb_mode="disabled",
)


# ===================
#       INPUTS
# ===================


def hindcast_features(features: list, max_depth: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Features of every bottom cell of the training-format grid (test.zarr), shallower than max_depth.

    Returns:
        X (n_cells, n_features) and the grid (lat2d, lon2d, cells), cells being the flat indices
        of the cells kept.
    """
    ds = xr.open_zarr(PATH_DATASET_TEST)
    lat2d, lon2d = np.meshgrid(ds.latitude.values, ds.longitude.values, indexing="ij")
    depth = ds.bathymetry.values.ravel()
    cells = np.where(np.isfinite(depth) & (depth <= max_depth))[0]

    columns = []
    for feature in features:
        variable, stat = split_feature(feature)
        da = ds[variable]
        if stat is None:
            columns.append(da.values.ravel()[cells])
        else:
            # (cells, time), as the stations in from_zarr_to_numpy
            values = da.transpose("latitude", "longitude", "time").values.reshape(-1, da.sizes["time"])[cells]
            columns.append(extract_temporal_statistics(xr.DataArray(values), [stat])[:, 0])
    return np.stack(columns, axis=1), (lat2d, lon2d, cells)


def clip_physical(X: np.ndarray, features: list) -> np.ndarray:
    r"""After a delta, quantities that cannot be negative are clipped at 0 (not temperature, nor the static inputs)."""
    X = X.copy()
    for j, feature in enumerate(features):
        variable, stat = split_feature(feature)
        if variable in STATIC_FEATURES:
            continue
        if variable != "votemper" or stat == "std":
            X[:, j] = np.maximum(X[:, j], 0)
    return X


# ===================
#     PREDICTION
# ===================


def summarize(samples: np.ndarray) -> dict:
    r"""Mean and 90% interval of every output, of the shares of the effect groups and of the total."""
    index = {v: i for i, v in enumerate(DATASET_OUTPUT_VARIABLES)}
    first_group = next(iter(OUTPUT_EFFECT_GROUPS.values()))
    total = samples[..., [index[m] for m in first_group]].sum(axis=-1)

    fields = {name: samples[..., i] for name, i in index.items()}
    fields["total_abundance"] = total
    for modalities in OUTPUT_EFFECT_GROUPS.values():
        for m in modalities:
            fields[f"{m}_share"] = samples[..., index[m]] / total

    out = {}
    for name, values in fields.items():
        out[name] = values.mean(axis=0)
        out[f"{name}_q05"], out[f"{name}_q95"] = np.quantile(values, [0.05, 0.95], axis=0)
    return out, fields


def predict_map(fitted, X_maps: list, args, rng, noise_sd: list | None = None, clip=None) -> list:
    r"""Summaries at every cell of the maps of X_maps, all predicted jointly cell by cell (chunks).

    With two maps (present, future) on the same cells, the change future - present is summarized
    too, with its 90% interval and the probability of an increase.

    Arguments:
        noise_sd: Optional standard deviations of the inputs (one (n, d) array per map, d = number of
                  features): the uncertainty of the inputs is then propagated through the fitted model.
                  args.input_draws draws of the inputs, each N(x, noise_sd^2) and independent between
                  maps and cells, with args.samples // args.input_draws samples of the model each.
        clip:     Optional function applied to the drawn inputs (e.g. no negative concentration).
    """
    n = len(X_maps[0])
    results = [dict() for _ in X_maps]
    change = {}
    for start in range(0, n, args.chunk):
        stop = min(start + args.chunk, n)
        X_chunk = np.concatenate([X[start:stop] for X in X_maps])
        if noise_sd is None:
            samples = predict_classifier(fitted, X_chunk, args, rng, noise=False)
        else:
            sd_chunk = np.concatenate([sd[start:stop] for sd in noise_sd])
            d = sd_chunk.shape[1]
            per_draw = argparse.Namespace(**{**vars(args), "samples": max(1, args.samples // args.input_draws)})
            draws = []
            for _ in range(args.input_draws):
                X_draw = X_chunk.copy()
                X_draw[:, :d] = X_draw[:, :d] + rng.standard_normal(sd_chunk.shape) * sd_chunk
                if clip is not None:
                    X_draw[:, :d] = clip(X_draw[:, :d])
                draws.append(predict_classifier(fitted, X_draw, per_draw, rng, noise=False))
            samples = np.concatenate(draws, axis=0)
        parts = np.split(samples, len(X_maps), axis=1)

        summaries = [summarize(part) for part in parts]
        for result, (summary, _) in zip(results, summaries):
            for name, values in summary.items():
                result.setdefault(name, []).append(values)
        if len(X_maps) == 2:
            fields_present, fields_future = summaries[0][1], summaries[1][1]
            for name in fields_present:
                delta = fields_future[name] - fields_present[name]
                change.setdefault(name, []).append(delta.mean(axis=0))
                q05, q95 = np.quantile(delta, [0.05, 0.95], axis=0)
                change.setdefault(f"{name}_q05", []).append(q05)
                change.setdefault(f"{name}_q95", []).append(q95)
                change.setdefault(f"{name}_p_increase", []).append((delta > 0).mean(axis=0))
        print(f"  cells {stop}/{n}", flush=True)

    results = [{k: np.concatenate(v) for k, v in r.items()} for r in results]
    change = {k: np.concatenate(v) for k, v in change.items()}
    return results, change


def extrapolation(X_train: np.ndarray, X_map: np.ndarray, stats_X) -> dict:
    r"""Number of features outside the training range, and distance to the nearest station."""
    outside = ((X_map < X_train.min(axis=0)) | (X_map > X_train.max(axis=0))).sum(axis=1)
    Xs_train, Xs_map = stats_X.standardize(np.unique(X_train, axis=0)), stats_X.standardize(X_map)
    tree = cKDTree(Xs_train)
    scale = np.median(tree.query(Xs_train, k=2)[0][:, 1])
    return {"n_outside_range": outside.astype(np.float64), "nn_distance_ratio": tree.query(Xs_map)[0] / scale}


def to_grid(fields: dict, grid: tuple, prefix: str = "") -> dict:
    r"""Flat cell values -> 2-D arrays of the grid (NaN elsewhere)."""
    lat2d, _, cells = grid
    out = {}
    for name, values in fields.items():
        array = np.full(lat2d.size, np.nan, dtype=np.float32)
        array[cells] = values
        out[prefix + name] = (("y", "x"), array.reshape(lat2d.shape))
    return out


# ===================
#        MAIN
# ===================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Map the traits with the frozen GP classifier.")
    parser.add_argument("--input", type=str, default=str(PATH_DATASET_TEST), help="test.zarr (present) or a clim_dayofyear_*.nc of a climate run.")
    parser.add_argument("--present", type=str, default=None, help="clim_dayofyear_*.nc of the same run over the present: delta method.")
    parser.add_argument("--poc", default="present", choices=["present", "ratio", "raw"], help="botfluxPOC of a climate run (other sign and magnitude): kept at present, relative change, or raw.")
    parser.add_argument("--delta_only", nargs="+", default=None, help="Sensitivity test: only these variables (e.g. votemper dox) or features (e.g. votemper_min) take their projected value, the others stay at present.")
    parser.add_argument("--max_depth", type=float, default=200, help="Bottom cells deeper than this are not predicted (m).")
    parser.add_argument("--features", nargs="+", default=DATASET_INPUT_FEATURES)
    parser.add_argument("--iterations", type=int, default=500, help="Adam steps on the ELBO.")
    parser.add_argument("--samples", type=int, default=500, help="Samples per cell for the summaries.")
    parser.add_argument("--chunk", type=int, default=500, help="Cells predicted jointly at once.")
    parser.add_argument("--plot", nargs="*", default=["total_abundance", "nn_distance_ratio"], help="Variables of the output to plot (PNG next to it).")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)), help="CPU threads of torch.")
    parser.add_argument("--output", "-o", type=str, required=True, help="Output NetCDF file, in FOLDER_MAPS unless the path is absolute.")
    args = parser.parse_args()
    args.__dict__.update(CONFIG)
    args.output = str(FOLDER_MAPS / args.output)  # unchanged if already absolute
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # Training on all the stations
    ds = xr.open_zarr(PATH_DATASET_TRAIN_VAL)
    X = select_features(from_zarr_to_numpy(ds, DATASET_INPUT_VARIABLES), input_feature_names(ds, DATASET_INPUT_VARIABLES), args.features)
    y = from_zarr_to_numpy(ds, DATASET_OUTPUT_VARIABLES)
    check_output_groups(y)
    start = time.time()
    fitted = fit_classifier(X, y, args)
    print(f"Fitted on {len(X)} stations ({time.time() - start:.0f} s)")

    # Inputs of the map(s)
    if args.input.endswith(".zarr"):
        X_hind, grid_hind = hindcast_features(args.features, args.max_depth)
        grid, X_maps, mode = grid_hind, [X_hind], "present"
    else:
        X_hind, grid_hind = hindcast_features(args.features, args.max_depth)
        X_future, grid = projection_features(args.input, args.features, args.max_depth)
        lat2d, lon2d, cells = grid
        lat2d_h, lon2d_h, cells_h = grid_hind
        match = nearest(lat2d_h.ravel()[cells_h], lon2d_h.ravel()[cells_h], lat2d.ravel()[cells], lon2d.ravel()[cells])
        X_present = X_hind[match]
        # Static inputs (sediment, and bathymetry if used) don't change: taken from the hindcast, not the run's own grid
        static = [j for j, f in enumerate(args.features) if f in STATIC_FEATURES]
        X_future[:, static] = X_present[:, static]
        poc = [j for j, f in enumerate(args.features) if split_feature(f)[0] == "botfluxPOC"]
        if args.present is not None:
            X_run_present, _ = projection_features(args.present, args.features, args.max_depth)
            dynamic = [j for j, f in enumerate(args.features) if f not in STATIC_FEATURES]
            X_ratio = X_future[:, poc] / X_run_present[:, poc]
            X_future[:, dynamic] = X_present[:, dynamic] + X_future[:, dynamic] - X_run_present[:, dynamic]
            X_future = clip_physical(X_future, args.features)
            if args.poc == "ratio":
                X_future[:, poc] = X_present[:, poc] * X_ratio
            mode = "projection, delta method"
        else:
            if args.poc == "ratio":
                raise ValueError("--poc ratio needs --present")
            mode = "projection, raw inputs"
        if args.poc == "present":
            X_future[:, poc] = X_present[:, poc]
        mode += f", POC flux {args.poc}"
        # Sensitivity test: only the chosen inputs change, all the others stay at their present value
        if args.delta_only:
            changed = [j for j, f in enumerate(args.features) if f in args.delta_only or split_feature(f)[0] in args.delta_only]
            if not changed:
                raise ValueError(f"--delta_only {args.delta_only} matches none of the features {args.features}")
            kept = [j for j in range(len(args.features)) if j not in changed]
            X_future[:, kept] = X_present[:, kept]
            mode += f", only {' '.join(args.features[j] for j in changed)} changed"
        X_maps = [X_present, X_future]
    if len(X_maps) == 2:
        print("Mean of the inputs over the cells (present hindcast -> projection):")
        for j, f in enumerate(args.features):
            print(f"  {f:18s} {np.nanmean(X_present[:, j]):12.4g} -> {np.nanmean(X_future[:, j]):12.4g}")
    print(f"{mode}: {len(X_maps[-1])} bottom cells shallower than {args.max_depth:g} m")

    # Prediction and extrapolation layers
    start = time.time()
    results, change = predict_map(fitted, X_maps, args, rng)
    print(f"Predicted ({time.time() - start:.0f} s)")

    lat2d, lon2d, _ = grid
    data = {}
    data.update(to_grid(results[-1], grid))
    data.update(to_grid(extrapolation(X, X_maps[-1], fitted["stats_X"]), grid))
    data.update(to_grid({f: X_maps[-1][:, j] for j, f in enumerate(args.features)}, grid, prefix="input_"))
    if change:
        data.update(to_grid(results[0], grid, prefix="present_"))
        data.update(to_grid(change, grid, prefix="change_"))
    out = xr.Dataset(data, coords={"lat": (("y", "x"), lat2d), "lon": (("y", "x"), lon2d)})
    out.attrs.update(
        mode=mode,
        input=args.input,
        present=str(args.present),
        poc=args.poc,
        max_depth=args.max_depth,
        features=" ".join(args.features),
        description="Mean and 5-95% quantiles of the expected outputs (model uncertainty, without noise between stations).",
    )
    out.to_netcdf(args.output)
    print(f"Written {args.output}")

    # Quick-look maps of a few variables (zoom on the NW shelf)
    for name in args.plot:
        if name in out:
            fig = plot_maps(out.lat.values, out.lon.values, out[name].values, name, bathy_nc_path=PATH_MODEL_BATHYMETRY)
            fig.savefig(f"{Path(args.output).with_suffix('')}_{name}.png", dpi=150, bbox_inches="tight")
