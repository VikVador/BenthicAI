r"""Permutation importance of the inputs of the GP, on the inner validation folds of the nested k-fold.

For every outer fold k and inner fold i (splits.csv of experiments/training/train.py), the GP is fitted on the inner
training folds and predicts the validation fold i: once with the true inputs, and with one input, or one group of
inputs, replaced by values drawn without replacement from the stations of the outer training set (the inner folds of
k together), --permutations times. A group is replaced as a block, so its statistics keep their joint values.
Drawing from the whole outer training set rather than from the few stations of one validation fold gives the input
its full distribution; it is the permutation of the column over the stations that the model can see.

Importance = R2 with the true inputs - R2 with the permuted ones (positive = the model relies on the input). The
validation predictions of an outer fold are pooled (every station of its training set once), R2 is computed per
modality as in experiments/diagnostics/tables.py (mean over the modalities of a trait; abundance as log), then
averaged over the permutations and the outer folds.

Outputs in <results>/permutation: runs/*.csv, importance_modalities.csv, importance_traits.csv and tables.md (the
three largest positive importances of every row in bold). Usage:
    python experiments/diagnostics/permutation.py -c experiments/training/configs/train_gp.yml
"""

import argparse
import numpy as np
import pandas as pd
import torch

from dawgz import after, job, schedule
from omegaconf import OmegaConf
from pathlib import Path

# isort: split
from benthic.data.const import MODEL_FEATURES
from benthic.data.dataset import load_stations, split_indices
from benthic.data.traits import TRAITS, targets
from benthic.evaluation import r2_columns
from benthic.models import gp

GROUPS = {
    "temperature": ["votemper_mean", "votemper_min"],
    "oxygen": ["dox_mean", "dox_min", "dox_std"],
}


def markdown(table: pd.DataFrame, columns: list, label: str) -> str:
    lines = [f"| {label} | R² | " + " | ".join(columns) + " |", "|---" * (len(columns) + 2) + "|"]
    for name, row in table.iterrows():
        top = row[columns][row[columns] > 0].nlargest(3).index
        cells = [f"**{row[c]:+.3f}**" if c in top else f"{row[c]:+.3f}" for c in columns]
        lines.append(f"| {name} | {row['R2']:.2f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Permutation importance of the inputs of the GP on the inner validation folds."
    )
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        required=True,
        help="Configuration of experiments/training/train.py.",
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=5,
        help="Permutations of every input or group, per fold.",
    )
    parser.add_argument(
        "--samples", type=int, default=128, help="Posterior samples of the GP per station."
    )
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    results = Path(config.Results).resolve()
    out = results / "permutation"
    (out / "runs").mkdir(parents=True, exist_ok=True)
    splits = pd.read_csv(results / "splits.csv")
    k_outer, k_inner = config.Splits.k_outer, config.Splits.k_inner
    cluster = dict(config.Cluster.gp)

    features = list(MODEL_FEATURES)
    stations = load_stations(features)
    X, T = stations["X"], targets(stations["y"])
    conditions = (
        {"none": []}
        | {g: [features.index(f) for f in fs] for g, fs in GROUPS.items()}
        | {f: [j] for j, f in enumerate(features)}
    )
    tasks = [(o, i) for o in range(k_outer) for i in range(k_inner)]

    @job(name="permutation", array=len(tasks), **cluster)
    def run(n: int) -> None:
        outer, inner = tasks[n]
        torch.set_num_threads(1), torch.manual_seed(n)
        rng = np.random.default_rng(n)
        train, validation = split_indices(splits, outer, inner)
        pool = split_indices(splits, outer, -1)[0]  # all the stations of the outer training set
        fitted = gp.fit(X[train], {t: v[train] for t, v in T.items()})
        frames = []
        for name, columns in conditions.items():
            for p in range(1 if name == "none" else args.permutations):
                X_val = X[validation].copy()
                if columns:
                    X_val[:, columns] = X[rng.choice(pool, size=len(validation), replace=False)][
                        :, columns
                    ]
                predicted = gp.predict(fitted, X_val, samples=args.samples, seed=n)
                for trait, modalities in TRAITS.items():
                    mean = (
                        predicted[trait][0]
                        if isinstance(predicted[trait], tuple)
                        else predicted[trait]
                    )
                    for k, modality in enumerate(modalities):
                        frames.append(
                            pd.DataFrame({
                                "condition": name,
                                "permutation": p,
                                "outer": outer,
                                "inner": inner,
                                "trait": trait,
                                "modality": modality,
                                "station": validation,
                                "observed": T[trait][validation, k],
                                "predicted": mean[:, k],
                            })
                        )
        pd.concat(frames, ignore_index=True).to_csv(
            out / "runs" / f"{outer}_{inner}.csv", index=False
        )

    @after(run)
    @job(name="permutation_tables", **dict(config.Cluster.aggregate))
    def tables() -> None:
        data = pd.concat(
            [pd.read_csv(out / "runs" / f"{o}_{i}.csv") for o, i in tasks], ignore_index=True
        )
        rows = []
        for (condition, p, outer, trait), frame in data.groupby([
            "condition",
            "permutation",
            "outer",
            "trait",
        ]):
            true = frame.pivot(index="station", columns="modality", values="observed")
            pred = frame.pivot(index="station", columns="modality", values="predicted")
            r2 = r2_columns(true.values, pred.values)
            rows += [
                {
                    "condition": condition,
                    "permutation": p,
                    "outer": outer,
                    "trait": trait,
                    "modality": m,
                    "r2": v,
                }
                for m, v in zip(true.columns, r2)
            ]
        scores = pd.DataFrame(rows)
        mean = (
            scores.groupby(["condition", "trait", "modality"])["r2"].mean().unstack("condition")
        )  # over permutations and outer folds
        base = mean["none"]
        importance = pd.DataFrame({c: base - mean[c] for c in conditions if c != "none"})
        importance.insert(0, "R2", base)
        importance.round(4).to_csv(out / "importance_modalities.csv")
        per_trait = importance.groupby(level="trait").mean().loc[[t for t in TRAITS]]
        per_trait.round(4).to_csv(out / "importance_traits.csv")
        per_mod = importance.copy()
        per_mod.index = [f"{t} · {m}" if m != t else t for t, m in per_mod.index]
        text = "\n\n".join([
            "## GROUPS, per trait\n\n"
            + markdown(per_trait.sort_values("R2", ascending=False), list(GROUPS), "Trait"),
            "## SINGLE INPUTS, per trait\n\n"
            + markdown(per_trait.sort_values("R2", ascending=False), features, "Trait"),
            "## GROUPS, per modality\n\n" + markdown(per_mod, list(GROUPS), "Modality"),
            "## SINGLE INPUTS, per modality\n\n" + markdown(per_mod, features, "Modality"),
        ])
        (out / "tables.md").write_text(text + "\n")

    schedule(run, tables, name="PERMUTATION", backend="slurm", export="ALL")
