r"""A side experiment: the multi-task transformer (benthic/models/transformer.py) on all the features of the run.

Same nested grouped k-fold as experiments/training/train.py (the splits.csv of its results folder):
    - search:  per outer fold and setting of GRID (dropout, mask_p), fit on the inner training folds of every
               inner split (one member), keep the predictions of the validation fold at every epoch of EPOCHS;
    - test:    per outer fold, the setting and number of epochs with the best mean R^2 over the traits on the
               inner validation folds pooled; fit of the ensemble on all the stations outside the outer fold,
               predictions of the outer fold with all the features, and with every feature (and every
               variable, its 3 statistics together) hidden, for the importance.

Outputs in <results>/transformer: search_<outer>_<setting>.csv, predictions_test.csv (model "transformer",
same format as the other models), importance.csv (R^2 per trait with every feature or variable hidden).

With --pretrained, every fit starts from the pre-trained tokenizer and blocks (pretrain.py) and the outputs
go to <results>/transformer_pretrained.

Runs in the environment neptune (azula), from the root of the repository:
    python experiments/transformer/train.py --results experiments/diagnostics/results_k10
"""

import argparse
import numpy as np
import pandas as pd
import torch

from dawgz import after, job, schedule
from itertools import product
from pathlib import Path

# isort: split
from benthic.data.dataset import load_stations, split_indices
from benthic.data.traits import TRAITS, targets
from benthic.evaluation import metrics_table
from benthic.models import transformer

VARIABLES = ["votemper", "dox", "poc", "par", "fCSED", "sCSED", "botfluxPOC", "botstress"]
FEATURES = [f"{v}_{s}" for v in VARIABLES for s in ("mean", "std", "min")] + ["hypoxia_days_log1p"]
GRID = [dict(dropout=d, mask_p=m) for d, m in product([0.1, 0.3], [0.15, 0.3])]
EPOCHS = (150, 300, 600)
CLUSTER = dict(account="bsmfc", partition="medium", cpus=1, ram="2GB")


def long_predictions(outer: int, stations: np.ndarray, T: dict, predicted: dict, hidden: str = "") -> pd.DataFrame:
    r"""Predictions in long format: one row per trait, modality and station."""
    frames = []
    for trait, modalities in TRAITS.items():
        mean, sd = predicted[trait]
        for k, modality in enumerate(modalities):
            frames.append(pd.DataFrame({
                "model": "transformer", "outer": outer, "inner": -1, "hidden": hidden, "trait": trait, "modality": modality,
                "station": stations, "observed": T[trait][stations, k], "predicted": mean[:, k], "sd": sd[:, k],
            }))
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nested k-fold of the multi-task transformer.")
    parser.add_argument("--results", type=str, required=True, help="Results folder of train.py (its splits.csv).")
    parser.add_argument("--pretrained", action="store_true", help="Start from <results>/transformer_pretrained/pretrained.pt (pretrain.py).")
    args = parser.parse_args()

    results = Path(args.results).resolve()
    out = results / ("transformer_pretrained" if args.pretrained else "transformer")
    init = torch.load(out / "pretrained.pt", weights_only=False) if args.pretrained else None
    out.mkdir(exist_ok=True)
    splits = pd.read_csv(results / "splits.csv")
    k_outer = splits.outer.max() + 1
    k_inner = int(splits["inner_0"].max() + 1)
    stations = load_stations(FEATURES)
    X, T = stations["X"], targets(stations["y"])
    tasks = [(o, s) for o in range(k_outer) for s in range(len(GRID))]

    @job(name="tr-search", array=len(tasks), time="01:00:00", **CLUSTER)
    def search(n: int) -> None:
        torch.set_num_threads(1)
        outer, s = tasks[n]
        frames = []
        for inner in range(k_inner):
            train, validation = split_indices(splits, outer, inner)
            fitted = transformer.fit(X[train], {t: v[train] for t, v in T.items()}, FEATURES, seed=inner, members=1, init=init,
                                     epochs=max(EPOCHS), checkpoints=EPOCHS, **GRID[s])
            for epoch in EPOCHS:
                p = transformer.predict(fitted, X[validation], epoch=epoch)
                frames.append(long_predictions(outer, validation, T, p).assign(inner=inner, setting=s, epoch=epoch))
        pd.concat(frames).to_csv(out / f"search_{outer}_{s}.csv", index=False)

    @after(search)
    @job(name="tr-test", array=k_outer, time="00:30:00", **CLUSTER)
    def test(outer: int) -> None:
        torch.set_num_threads(1)
        found = pd.concat([pd.read_csv(out / f"search_{outer}_{s}.csv") for s in range(len(GRID))])
        scores = {
            key: metrics_table(frame).r2.mean()
            for key, frame in found.groupby(["setting", "epoch"])
        }
        setting, epoch = max(scores, key=scores.get)
        train, held = split_indices(splits, outer, -1)
        fitted = transformer.fit(X[train], {t: v[train] for t, v in T.items()}, FEATURES, seed=100 + outer, epochs=int(epoch), init=init, **GRID[setting])
        frames = [long_predictions(outer, held, T, transformer.predict(fitted, X[held]))]
        hide = {f: [f] for f in FEATURES} | {v: [f for f in FEATURES if f.startswith(v + "_")] for v in VARIABLES}
        hide["hypoxia_days_log1p"] = ["hypoxia_days_log1p"]
        for name, features in hide.items():
            hidden = np.isin(FEATURES, features)
            frames.append(long_predictions(outer, held, T, transformer.predict(fitted, X[held], hidden=hidden), hidden=name))
        pd.concat(frames).to_csv(out / f"test_{outer}.csv", index=False)
        pd.DataFrame([{"outer": outer, **GRID[setting], "epochs": int(epoch), "r2_validation": scores[(setting, epoch)]}]).to_csv(
            out / f"chosen_{outer}.csv", index=False
        )

    @after(test)
    @job(name="tr-aggregate", time="00:20:00", **CLUSTER)
    def aggregate() -> None:
        tests = pd.concat([pd.read_csv(out / f"test_{o}.csv") for o in range(k_outer)], ignore_index=True)
        full = tests[tests.hidden.isna()].drop(columns="hidden")
        assert not full.duplicated(["trait", "modality", "station"]).any()
        full.to_csv(out / "predictions_test.csv", index=False)
        rows = []
        for hidden, frame in tests.fillna({"hidden": ""}).groupby("hidden"):
            rows.append(metrics_table(frame.drop(columns="hidden"))[["trait", "r2"]].assign(hidden=hidden or "none"))
        pd.concat(rows).to_csv(out / "importance.csv", index=False)
        pd.concat([pd.read_csv(out / f"chosen_{o}.csv") for o in range(k_outer)]).to_csv(out / "chosen.csv", index=False)

    # The jobs inherit the environment of the shell (neptune activated, PYTHONPATH at the root of the repository)
    schedule(aggregate, name="BENTHIC-TR", backend="slurm", export="ALL")
