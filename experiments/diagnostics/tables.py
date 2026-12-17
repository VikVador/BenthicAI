r"""Tables of the scores of the models (benthic/evaluation.py), from the predictions of experiments/training/train.py.

    - metrics_test.csv:       per model and trait, on the outer test folds pooled (every station predicted once),
    - metrics_validation.csv: per model and trait, on the inner validation folds, pooled per outer fold, then
                              averaged over the outer folds (mean and standard deviation).

Usage:
    python experiments/diagnostics/tables.py --results experiments/diagnostics/results
"""

import argparse
import pandas as pd

from pathlib import Path

# isort: split
from benthic.evaluation import metrics_table

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tables of the scores of the models.")
    parser.add_argument("--results", type=str, default="experiments/diagnostics/results")
    args = parser.parse_args()
    results = Path(args.results)

    test = pd.read_csv(results / "predictions_test.csv")
    assert not test.duplicated([
        "model",
        "trait",
        "modality",
        "station",
    ]).any(), "A station is predicted twice in the test folds"
    table = metrics_table(test)
    table.to_csv(results / "metrics_test.csv", index=False)

    validation = pd.read_csv(results / "predictions_validation.csv")
    per_outer = []
    for outer, frame in validation.groupby("outer"):
        per_outer.append(metrics_table(frame).assign(outer=outer))
    per_outer = pd.concat(per_outer)
    summary = (
        per_outer.groupby(["model", "trait"], sort=False)
        .agg(
            r2=("r2", "mean"), r2_outer_std=("r2", "std"), rmse=("rmse", "mean"), sd=("sd", "mean")
        )
        .reset_index()
    )
    summary.to_csv(results / "metrics_validation.csv", index=False)

    pd.set_option("display.width", 200)
    print(table.pivot(index="trait", columns="model", values="r2").round(3))
