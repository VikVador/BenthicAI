#!/bin/bash
# --------------
# Job parameters
# --------------
#SBATCH --account=bsmfc
#SBATCH --job-name=GPC
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --partition=medium
#
# One run of experiments/run_gp_classifier.py; every argument of sbatch after this script
# is passed to it (e.g. sbatch gp_classifier.sbatch --priors -o gpc_priors).
# Output CSVs are written at the root of the repository, logs in cluster/logs/.
#
# ----
# Main
# ----
module purge
source ~/miniconda3/etc/profile.d/conda.sh
conda activate benthic

cd ~/BenthicAI
python experiments/run_gp_classifier.py --threads ${SLURM_CPUS_PER_TASK} "$@"
