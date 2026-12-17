r"""LaTeX table of the test scores of the Gaussian process, for every modality of every trait.

Scores on the outer test folds pooled (every station predicted once): R^2, RMSE and predictive SD of every
modality, and its typical range (25th-75th percentiles of the observations). Traits in the order of their mean
R^2 over their modalities. Needs the booktabs and multirow packages. Output: <results>/table_gp.tex.

Usage, from the root of the repository:
    python experiments/paper/table.py --results experiments/diagnostics/results
"""

import argparse
import numpy as np
import pandas as pd

from pathlib import Path

# isort: split
from benthic.data.traits import NAMES, modality_label
from benthic.evaluation import r2_columns

MODEL = "gp"
CAPTION = (
    r"Test scores of the Gaussian process for every modality of every trait (outer folds of the nested "
    r"cross-validation, every station predicted once, $n = {n}$). Typical range: 25th--75th percentiles of the "
    r"observations. RMSE in the unit of the target (share, index, or log of the total abundance); SD: predictive "
    r"standard deviation, averaged over the stations."
)


def latex(text: str) -> str:
    return text.replace("–", "--").replace("< ", "$<$ ").replace("> ", "$>$ ").replace("_", r"\_")


def scores(frame: pd.DataFrame) -> pd.DataFrame:
    r"""One row per modality of a trait: R^2, RMSE, SD and typical range."""
    modalities = list(frame.modality.unique())
    true, pred, sd = (
        frame.pivot(index="station", columns="modality", values=key)[modalities].values
        for key in ("observed", "predicted", "sd")
    )
    q25, q75 = np.percentile(true, [25, 75], axis=0)
    return pd.DataFrame({
        "modality": modalities,
        "r2": r2_columns(true, pred),
        "rmse": np.sqrt(((true - pred) ** 2).mean(axis=0)),
        "sd": sd.mean(axis=0),
        "q25": q25,
        "q75": q75,
    })


def table(test: pd.DataFrame) -> str:
    r"""The LaTeX table of the test predictions of the GP."""
    traits = {trait: scores(frame) for trait, frame in test.groupby("trait", sort=False)}
    order = sorted(traits, key=lambda t: -traits[t].r2.mean())
    lines = [
        r"\begin{table}[p]",
        r"\centering",
        r"\small",
        r"\caption{" + CAPTION.format(n=test.station.nunique()) + "}",
        r"\label{tab:gp-scores}",
        r"\begin{tabular}{llcrrr}",
        r"\toprule",
        r"Trait & Modality & Typical range & $R^2$ & RMSE & SD \\",
        r"\midrule",
    ]
    for i, trait in enumerate(order):
        rows = traits[trait]
        name = NAMES[trait] + (" (log)" if trait == "total_abundance" else "")
        for j, row in enumerate(rows.itertuples()):
            label = "--" if len(rows) == 1 else latex(modality_label(trait, row.modality))
            first = (
                (rf"\multirow{{{len(rows)}}}{{*}}{{{name}}}" if len(rows) > 1 else name)
                if j == 0
                else ""
            )
            lines.append(
                rf"{first} & {label} & {row.q25:.2f}--{row.q75:.2f} & {row.r2:.2f} & {row.rmse:.3f} & {row.sd:.3f} \\"
            )
        if i < len(order) - 1:
            single = len(rows) == 1 and len(traits[order[i + 1]]) == 1
            lines.append(r"\addlinespace" if single else r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LaTeX table of the scores of the Gaussian process."
    )
    parser.add_argument("--results", type=str, default="experiments/diagnostics/results")
    args = parser.parse_args()
    results = Path(args.results)

    test = pd.read_csv(results / "predictions_test.csv")
    text = table(test[test.model == MODEL])
    (results / "table_gp.tex").write_text(text)
    print(text)
