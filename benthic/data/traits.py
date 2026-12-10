r"""The 17 traits predicted by the models, and their targets.

A trait is a block of columns ("modalities") of the 55 outputs of the stations:
    - 8 proportion traits: shares of K modalities summing to 1,
    - 4 effect traits: counts of K modalities summing to the station total, modelled as shares,
    - 4 indices (de, mi, ir, dep) in [0, 1], one column each,
    - the total abundance, modelled as log(total), the total being the sum of an effect trait.

Every model predicts the targets of a trait: the shares (n, K) of a composition, the index (n, 1) or
log(total) (n, 1). The metrics are computed on these targets.
"""

import numpy as np

# isort: split
from benthic.data.const import (
    DATASET_OUTPUT_VARIABLES,
    OUTPUT_EFFECT_GROUPS,
    OUTPUT_INDEPENDENT_VARIABLES,
    OUTPUT_PROPORTION_GROUPS,
)
from benthic.data.tools import check_output_groups

INDEX = {name: i for i, name in enumerate(DATASET_OUTPUT_VARIABLES)}

# Modalities (target columns) of every trait, in the order of the tables
COMPOSITIONS = {**OUTPUT_PROPORTION_GROUPS, **OUTPUT_EFFECT_GROUPS}
INDICES = list(OUTPUT_INDEPENDENT_VARIABLES)
TOTAL = "total_abundance"
TRAITS = {**COMPOSITIONS, **{v: [v] for v in INDICES}, TOTAL: ["log_total_abundance"]}

# Kind of every trait: "composition", "index" or "total"
KIND = {
    **{t: "composition" for t in COMPOSITIONS},
    **{t: "index" for t in INDICES},
    TOTAL: "total",
}


def targets(y: np.ndarray) -> dict[str, np.ndarray]:
    r"""Targets of every trait from the outputs of the stations.

    Arguments:
        y: (n, 55) outputs, ordered as DATASET_OUTPUT_VARIABLES.

    Returns:
        {trait: (n, K)}: shares of the compositions (effect traits divided by the station total),
        the indices as (n, 1), and log(total abundance) as (n, 1).
    """
    total = check_output_groups(y)
    out = {}
    for trait, modalities in COMPOSITIONS.items():
        p = np.clip(y[:, [INDEX[m] for m in modalities]], 0, None)
        out[trait] = p / p.sum(axis=1, keepdims=True)
    for trait in INDICES:
        out[trait] = np.clip(y[:, [INDEX[trait]]], 0, 1)
    out[TOTAL] = np.log(total)[:, None]
    return out
