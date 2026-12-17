r"""Train the 4 models by nested grouped k-fold, then the final GP and its maps.

Splits (benthic/data/dataset.py, saved in <results>/splits.csv): the stations are split into k_outer test
folds, groups (stations of the same cell) kept together; for every outer fold, the stations outside it are
split into k_inner validation folds.

Jobs (dawgz):
    - gp:        one fit of a GP model (gp, gp_means) per outer fold and split: every inner split (train on
                 the inner training folds, predict the validation fold) and the outer split (train on all the
                 stations outside the outer fold, predict it);
    - baseline:  per reference model (linear, forest) and outer fold: for every trait, the hyperparameters of
                 GRIDS with the best R^2 on the inner validation folds, then the fit on all the stations outside
                 the outer fold, predicting it;
    - final:     the final GP, on all the stations, predicting the cells of the run shallower than max_depth,
                 one job per scenario and period;
    - aggregate: gathers the predictions into predictions_test.csv and predictions_validation.csv.

Outputs in <results>: splits.csv, runs/*.csv (predictions of every job), predictions_test.csv,
predictions_validation.csv, hyperparameters.csv, final_gp.pt (the GP and the names of its inputs) and
maps/<scenario>_<period>.nc (mean and SD of every modality, the total abundance and the inputs of every cell).

Usage:
    python experiments/training/train.py -c experiments/training/configs/train.yml [-b async]
"""

import argparse
import numpy as np
import pandas as pd
import torch

from dawgz import after, job, schedule
from omegaconf import OmegaConf
from pathlib import Path

# isort: split
from benthic.config import FOLDER_RUN_FEATURES, HR_PERIODS
from benthic.data.climate import read_run_features
from benthic.data.const import MODEL_FEATURES
from benthic.data.dataset import load_stations, nested_splits, split_indices
from benthic.data.traits import TRAITS, targets
from benthic.evaluation import r2_columns
from benthic.models import baselines, gp

INPUTS = {"full": MODEL_FEATURES, "means": [f for f in MODEL_FEATURES if f.endswith("_mean")]}


def long_predictions(
    model: str, outer: int, inner: int, stations: np.ndarray, T: dict, predicted: dict
) -> pd.DataFrame:
    r"""Predictions of a split in long format: one row per trait, modality and station."""
    frames = []
    for trait, modalities in TRAITS.items():
        mean, sd = (
            predicted[trait] if isinstance(predicted[trait], tuple) else (predicted[trait], None)
        )
        for k, modality in enumerate(modalities):
            frames.append(
                pd.DataFrame({
                    "model": model,
                    "outer": outer,
                    "inner": inner,
                    "trait": trait,
                    "modality": modality,
                    "station": stations,
                    "observed": T[trait][stations, k],
                    "predicted": mean[:, k],
                    "sd": np.nan if sd is None else sd[:, k],
                })
            )
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the models by nested grouped k-fold, then the final GP."
    )
    parser.add_argument(
        "--config", "-c", type=str, required=True, help="Path to the .yml configuration."
    )
    parser.add_argument(
        "--backend",
        "-b",
        type=str,
        default="slurm",
        choices=["slurm"],
        help="Slurm only (the async backend of dawgz crashes with torch and netCDF in threads).",
    )
    parser.add_argument(
        "--only",
        type=str,
        nargs="+",
        default=None,
        help="Run only these jobs (gp, baseline, final); aggregate follows gp and baseline.",
    )
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    results = Path(config.Results).resolve()
    (results / "runs").mkdir(parents=True, exist_ok=True)
    (results / "maps").mkdir(parents=True, exist_ok=True)
    cluster = {name: dict(resources) for name, resources in config.Cluster.items()}
    k_outer, k_inner = config.Splits.k_outer, config.Splits.k_inner

    # The splits are computed once, here, and read by every job
    stations = load_stations(MODEL_FEATURES)
    splits = nested_splits(stations["groups"], k_outer, k_inner, config.Splits.seed)
    splits.to_csv(results / "splits.csv", index=False)

    models = dict(config.Models)
    gp_tasks = [
        (m, o, i)
        for m in models
        if models[m]["kind"] == "gp"
        for o in range(k_outer)
        for i in [-1, *range(k_inner)]
    ]
    baseline_tasks = [
        (m, o) for m in models if models[m]["kind"] == "baseline" for o in range(k_outer)
    ]
    periods = [(s, p) for s, ps in HR_PERIODS.items() for p in ps]

    # Inputs of every input set and targets, read once here (the jobs only close over them)
    T_all = targets(stations["y"])
    X_sets = {key: load_stations(features)["X"] for key, features in INPUTS.items()}

    def data(model: str):
        return X_sets[models[model]["inputs"]], T_all

    @job(name="gp", array=len(gp_tasks), **cluster["gp"])
    def fit_gp(n: int) -> None:
        model, outer, inner = gp_tasks[n]
        torch.set_num_threads(1), torch.manual_seed(n)
        X, T = data(model)
        train, evaluation = split_indices(splits, outer, inner)
        fitted = gp.fit(X[train], {t: v[train] for t, v in T.items()})
        predicted = gp.predict(fitted, X[evaluation], samples=config.Prediction.samples, seed=n)
        long_predictions(model, outer, inner, evaluation, T, predicted).to_csv(
            results / "runs" / f"{model}_{outer}_{inner}.csv", index=False
        )

    def fit_baseline(n: int) -> None:
        from joblib import Parallel, delayed

        model, outer = baseline_tasks[n]
        X, T = data(model)
        grid = baselines.GRIDS[model]
        inner_splits = [split_indices(splits, outer, i) for i in range(k_inner)]

        def search(trait: str) -> tuple:
            r"""Hyperparameters of the best pooled R^2 on the validation folds, and their validation predictions."""
            best = None
            for params in grid:
                pred = np.zeros_like(T[trait])
                for train, validation in inner_splits:
                    pred[validation] = baselines.predict(
                        baselines.fit(model, trait, X[train], T[trait][train], params),
                        X[validation],
                    )
                seen = np.concatenate([v for _, v in inner_splits])
                score = np.nanmean(r2_columns(T[trait][seen], pred[seen]))
                if best is None or score > best[0]:
                    best = (score, params, pred)
            return trait, best[1], best[2]

        chosen = Parallel(n_jobs=cluster["baseline"]["cpus"])(delayed(search)(t) for t in TRAITS)
        train, test = split_indices(splits, outer, -1)
        tests = {}
        for t, params, _ in chosen:
            fitted = baselines.fit(model, t, X[train], T[t][train], params)
            sd = baselines.predict_sd(fitted, X[test])
            tests[t] = (
                baselines.predict(fitted, X[test])
                if sd is None
                else (baselines.predict(fitted, X[test]), sd)
            )
        frames = [long_predictions(model, outer, -1, test, T, tests)]
        for i, (_, validation) in enumerate(inner_splits):
            frames.append(
                long_predictions(
                    model, outer, i, validation, T, {t: pred[validation] for t, _, pred in chosen}
                )
            )
        pd.concat(frames).to_csv(results / "runs" / f"{model}_{outer}.csv", index=False)
        pd.DataFrame([
            {"model": model, "outer": outer, "trait": t, **{k: str(v) for k, v in params.items()}}
            for t, params, _ in chosen
        ]).to_csv(results / "runs" / f"{model}_{outer}_params.csv", index=False)

    # A job array cannot be empty: the baseline job exists only when the configuration has baseline models
    fit_baseline = (
        job(name="baseline", array=len(baseline_tasks), **cluster["baseline"])(fit_baseline)
        if baseline_tasks
        else None
    )
    fit_gp = fit_gp if gp_tasks else None

    final_path = results / "final_gp.pt"

    @job(name="final_fit", **cluster["final"])
    def fit_final() -> None:
        torch.set_num_threads(1), torch.manual_seed(0)
        X, T = data(config.Final.model)
        features = INPUTS[models[config.Final.model]["inputs"]]
        torch.save(
            {"features": features, **gp.fit(X, T)}, final_path
        )  # the names of its inputs, in order

    @after(fit_final)
    @job(name="final_maps", array=len(periods), **cluster["final"])
    def map_final(n: int) -> None:
        import xarray as xr

        scenario, period = periods[n]
        model = config.Final.model
        fitted = torch.load(final_path, weights_only=False)
        features = fitted["features"]
        X_cells, _, (lat2d, lon2d, cells) = read_run_features(
            str(FOLDER_RUN_FEATURES / f"{scenario}_{period}.nc"), features, config.Final.max_depth
        )
        predicted = gp.predict(
            fitted, X_cells, samples=config.Final.samples, seed=n, abundance=True
        )

        def field(values: np.ndarray) -> np.ndarray:
            out = np.full(lat2d.size, np.nan, dtype=np.float32)
            out[cells] = values
            return out.reshape(lat2d.shape)

        variables = {}
        for trait, modalities in TRAITS.items():
            mean, sd = predicted[trait]
            for k, modality in enumerate(modalities):
                variables[f"{modality}_mean"] = (("y", "x"), field(mean[:, k]))
                variables[f"{modality}_sd"] = (("y", "x"), field(sd[:, k]))
        variables["total_abundance_mean"] = (("y", "x"), field(predicted["abundance"][0][:, 0]))
        variables["total_abundance_sd"] = (("y", "x"), field(predicted["abundance"][1][:, 0]))
        for f, name in enumerate(features):
            variables[f"input_{name}"] = (("y", "x"), field(X_cells[:, f]))
        ds = xr.Dataset(
            variables, coords={"nav_lat": (("y", "x"), lat2d), "nav_lon": (("y", "x"), lon2d)}
        )
        ds.attrs = {
            "model": model,
            "scenario": scenario,
            "period": period,
            "max_depth": config.Final.max_depth,
            "samples": config.Final.samples,
        }
        ds.to_netcdf(results / "maps" / f"{scenario}_{period}.nc")

    @after(*[j for j in (fit_gp, fit_baseline) if j is not None])
    @job(name="aggregate", **cluster["aggregate"])
    def aggregate() -> None:
        expected = [f"{m}_{o}_{i}.csv" for m, o, i in gp_tasks] + [
            f"{m}_{o}.csv" for m, o in baseline_tasks
        ]
        runs = [pd.read_csv(results / "runs" / name) for name in expected]
        predictions = pd.concat(runs, ignore_index=True)
        predictions[predictions.inner < 0].to_csv(results / "predictions_test.csv", index=False)
        predictions[predictions.inner >= 0].to_csv(
            results / "predictions_validation.csv", index=False
        )
        params = [pd.read_csv(results / "runs" / f"{m}_{o}_params.csv") for m, o in baseline_tasks]
        if params:
            pd.concat(params, ignore_index=True).to_csv(
                results / "hyperparameters.csv", index=False
            )

    jobs = {
        name: j
        for name, j in {"gp": fit_gp, "baseline": fit_baseline, "final": map_final}.items()
        if j is not None
    }
    chosen = [jobs[name] for name in (args.only or jobs) if name in jobs]
    trained = [j for j in (fit_gp, fit_baseline) if j is not None and j in chosen]
    schedule(
        *chosen,
        *([aggregate] if trained else []),
        name="BENTHIC",
        backend=args.backend,
        export="ALL",
    )
