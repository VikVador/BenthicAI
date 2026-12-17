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


# ===================
#       NAMES
# ===================
# Names of the traits, of the posegrp modalities and of the indices, as in figures and tables. The indices follow
# Chevalier et al. (2025), Table 3: de is biodeposition (body mass x suspension feeding), dep deposit feeding
# (body mass x deposit feeding).
NAMES = {
    "de": "Biodeposition", "mi": "Biomixing", "ir": "Bioirrigation", "dep": "Deposit feeding",
    "total_abundance": "Total abundance",
    "posegrp1": "Episodic", "posegrp2": "Opportunistics", "posegrp3": "Precocial",
    "body_mass": "Body mass", "life_span": "Life span", "sexuality": "Sexuality",
    "offspring_development": "Offspring development", "mobility": "Mobility", "posegrp": "Posegrp",
    "feeding_type": "Feeding type", "substratum_depth_occupancy": "Substratum depth",
    "endo_bioconstruction_type": "Bioconstruction type", "endo_bioconstruction_depth": "Bioconstruction depth",
    "sediment_mixing_type": "Sediment mixing", "ventilation_pumping": "Ventilation pumping",
}  # fmt: skip

# Unit of the total abundance (the other targets are shares or indices, without unit)
UNIT_ABUNDANCE = r"[$-$]"

# Labels that modality_label cannot guess from the name of the modality
LABELS = {
    "substratum_depth_occupancy_0": "0 (surface)",
    "endo_bioconstruction_depth_none_surficial": "None or surficial",
}

# Trait and column of every modality, e.g. MODALITY["posegrp2"] = ("posegrp", 1), MODALITY["mi"] = ("mi", 0)
MODALITY = {
    m: (trait, k) for trait, modalities in TRAITS.items() for k, m in enumerate(modalities)
}


def modality_label(trait: str, modality: str) -> str:
    r"""Short label of a modality: its name without the trait, numbers as ranges (e.g. "1–3", "< 1", "> 20")."""
    if modality in NAMES:
        return NAMES[modality]
    if modality in LABELS:
        return LABELS[modality]
    text = modality.replace(trait + "_", "").replace("_", " ")
    parts = text.split()
    if parts and all(q.replace(".", "").isdigit() for q in parts):
        v = [f"{float(q):g}" for q in parts]
        first = modality == TRAITS[trait][0]
        return f"{v[0]}–{v[1]}" if len(v) == 2 else (f"< {v[0]}" if first else f"> {v[0]}")
    return text[0].upper() + text[1:]
