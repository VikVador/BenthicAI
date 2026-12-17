r"""Every result after the training (experiments/training/train.py), as Slurm jobs (dawgz), one per script:

    - tables:   scores of the 4 models (experiments/diagnostics/tables.py),
    - table:    LaTeX table of the scores of the GP (experiments/paper/table.py),
    - maps:     figures of the diagnostics (experiments/diagnostics/figures.py),
    - paper:    figures of the paper (experiments/paper/figures.py),
    - ood:      inputs out of the training range (experiments/paper/ood.py),
    - response: response of the traits to temperature and oxygen (experiments/paper/response.py).

Usage, from the root of the repository, once the jobs of train.py are done:
    python experiments/results.py -c experiments/training/configs/train.yml [--only paper ood]
"""

import argparse
import subprocess
import sys

from dawgz import job, schedule
from omegaconf import OmegaConf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCRIPTS = {
    "tables": "experiments/diagnostics/tables.py",
    "table": "experiments/paper/table.py",
    "maps": "experiments/diagnostics/figures.py",
    "paper": "experiments/paper/figures.py",
    "ood": "experiments/paper/ood.py",
    "response": "experiments/paper/response.py",
}
RESOURCES = {name: dict(cpus=1, ram="16GB", time="01:00:00") for name in SCRIPTS}
RESOURCES["response"] = dict(cpus=4, ram="16GB", time="02:00:00")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Every result after the training, as Slurm jobs.")
    parser.add_argument(
        "--config", "-c", type=str, required=True, help="Configuration of the training."
    )
    parser.add_argument(
        "--only", type=str, nargs="+", default=list(SCRIPTS), choices=list(SCRIPTS)
    )
    parser.add_argument("--partition", type=str, default="batch")
    parser.add_argument("--account", type=str, default="bsmfc")
    args = parser.parse_args()
    results = str((ROOT / OmegaConf.load(args.config).Results).resolve())

    def script(name: str):
        def run():
            subprocess.run(
                [sys.executable, SCRIPTS[name], "--results", results], cwd=ROOT, check=True
            )

        return job(
            run, name=name, account=args.account, partition=args.partition, **RESOURCES[name]
        )

    schedule(*[script(name) for name in args.only], name="RESULTS", backend="slurm", export="ALL")
