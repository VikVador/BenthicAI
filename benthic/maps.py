r"""Maps of the traits: prediction cell by cell, summaries, extrapolation layers.

A map stores, for every output, the mean and the 90% interval (5% and 95% quantiles) of the expected value
(softmax(f), sigmoid(f), exp(f)): the uncertainty of the model, without the scatter between stations.
Effect traits are also stored as shares (<modality>_share) and the station total as total_abundance. When a
present and a future map are predicted together on the same cells, they are sampled jointly, so the change
future - present has a meaningful interval and probability of increase.
"""

import numpy as np

from scipy.spatial import cKDTree

# isort: split
from benthic.data.const import DATASET_OUTPUT_VARIABLES, OUTPUT_EFFECT_GROUPS
from benthic.model import predict_classifier


def summarize(samples: np.ndarray) -> tuple[dict, dict]:
    r"""Mean and 90% interval of every output, of the shares of the effect groups and of the total.

    Returns:
        The summaries, and the samples of every field (to compute changes).
    """
    index = {v: i for i, v in enumerate(DATASET_OUTPUT_VARIABLES)}
    total = samples[..., [index[m] for m in next(iter(OUTPUT_EFFECT_GROUPS.values()))]].sum(axis=-1)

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


def predict_map(
    fitted: dict,
    X_maps: list,
    samples: int,
    chunk: int,
    rng: np.random.Generator,
    noise_sd: list | None = None,
    input_draws: int = 50,
    clip=None,
) -> tuple[list, dict]:
    r"""Summaries at every cell of the maps of X_maps, all predicted jointly, chunk of cells by chunk.

    With two maps (present, future) on the same cells, the change future - present is summarized too,
    with its 90% interval and the probability of an increase (p_increase).

    Arguments:
        noise_sd:    Optional standard deviations of the inputs (one (n, d) array per map): the uncertainty of
                     the inputs is then propagated through the fitted model, with input_draws draws of the
                     inputs, each N(x, noise_sd^2) and independent between maps and cells, and
                     samples // input_draws samples of the model each.
        clip:        Optional function applied to the drawn inputs (e.g. no negative concentration).

    Returns:
        One dictionary of summaries per map, and the dictionary of the change (empty with one map).
    """
    n = len(X_maps[0])
    results = [dict() for _ in X_maps]
    change = {}
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        X_chunk = np.concatenate([X[start:stop] for X in X_maps])
        if noise_sd is None:
            draws = predict_classifier(fitted, X_chunk, samples, rng, noise=False)
        else:
            sd_chunk = np.concatenate([sd[start:stop] for sd in noise_sd])
            draws = []
            for _ in range(input_draws):
                X_draw = X_chunk + rng.standard_normal(sd_chunk.shape) * sd_chunk
                if clip is not None:
                    X_draw = clip(X_draw)
                draws.append(predict_classifier(fitted, X_draw, max(1, samples // input_draws), rng, noise=False))
            draws = np.concatenate(draws, axis=0)
        parts = np.split(draws, len(X_maps), axis=1)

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
    r"""Extrapolation layers of a map.

    n_outside_range:   number of inputs outside the [min, max] of the stations.
    nn_distance_ratio: distance (standardized inputs) to the nearest station, divided by the median distance
                       between a station and its nearest neighbour: about 1 = interpolation, > 3 = extrapolation.
    """
    outside = ((X_map < X_train.min(axis=0)) | (X_map > X_train.max(axis=0))).sum(axis=1)
    Xs_train, Xs_map = stats_X.standardize(np.unique(X_train, axis=0)), stats_X.standardize(X_map)
    tree = cKDTree(Xs_train)
    scale = np.median(tree.query(Xs_train, k=2)[0][:, 1])
    return {"n_outside_range": outside.astype(np.float64), "nn_distance_ratio": tree.query(Xs_map)[0] / scale}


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


def to_grid(fields: dict, grid: tuple, prefix: str = "") -> dict:
    r"""Flat cell values -> 2-D arrays (y, x) of the grid (lat2d, lon2d, cells), NaN elsewhere."""
    lat2d, _, cells = grid
    out = {}
    for name, values in fields.items():
        array = np.full(lat2d.size, np.nan, dtype=np.float32)
        array[cells] = values
        out[prefix + name] = (("y", "x"), array.reshape(lat2d.shape))
    return out
