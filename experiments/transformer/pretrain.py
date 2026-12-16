r"""Pre-training of the transformer by masked reconstruction on the cells of the run (no traits).

The cells of the 5 periods (present and the 4 futures) give about 73 000 examples of the 25 features of
experiments/transformer/train.py; pretrain (benthic/models/transformer.py) learns to reconstruct hidden features.
The traits of the stations are never used, so the pre-trained model can serve every fold.

Output: <results>/transformer_pretrained/pretrained.pt, and history.csv (held-out masked error per epoch).

Usage (environment neptune, from the root of the repository):
    python experiments/transformer/pretrain.py --results experiments/diagnostics/results_k10
"""

import argparse
import numpy as np
import pandas as pd
import torch

from dawgz import job, schedule
from pathlib import Path

# isort: split
from benthic.config import FOLDER_RUN_FEATURES, HR_PERIODS
from benthic.data.climate import read_run_features
from benthic.models import transformer
from experiments.transformer.train import FEATURES

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-training of the transformer on the cells of the run.")
    parser.add_argument("--results", type=str, required=True)
    args = parser.parse_args()
    out = Path(args.results).resolve() / "transformer_pretrained"
    out.mkdir(parents=True, exist_ok=True)

    @job(name="tr-pretrain", cpus=8, ram="8GB", time="02:00:00", account="bsmfc", partition="medium")
    def pretrain() -> None:
        torch.set_num_threads(8)
        X = np.concatenate([
            read_run_features(str(FOLDER_RUN_FEATURES / f"{s}_{p}.nc"), FEATURES)[0] for s, ps in HR_PERIODS.items() for p in ps
        ])
        print(f"{len(X)} cells", flush=True)
        model = transformer.pretrain(X, FEATURES, log=lambda m: print(m, flush=True))
        torch.save(model, out / "pretrained.pt")
        pd.DataFrame({"epoch": np.arange(1, len(model["history"]) + 1), "masked_error": model["history"]}).to_csv(out / "history.csv", index=False)

    schedule(pretrain, name="BENTHIC-PRE", backend="slurm", export="ALL")
