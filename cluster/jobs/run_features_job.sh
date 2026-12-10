#!/bin/bash
# --------------
# Job parameters
# --------------
#SBATCH --account=bsmfc
#SBATCH --job-name=RUN_FEATURES
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --partition=debug
#SBATCH --output=../logs/run_features.log
#SBATCH --error=../logs/run_features.err
#
# Decadal input features of the HR run with their year-to-year sigma (experiments/build_run_features.py),
# for ECE_hist and the 4 futures; arguments are passed to it (e.g. --scenarios ECE_hist).
# Submit from cluster/jobs: sbatch run_features_job.sh
#
# ----
# Main
# ----
module purge
source ~/miniconda3/etc/profile.d/conda.sh
conda activate benthic

cd ~/BenthicAI
python experiments/build_run_features.py "$@"
