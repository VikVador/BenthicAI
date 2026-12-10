#!/bin/bash
# --------------
# Job parameters
# --------------
#SBATCH --account=bsmfc
#SBATCH --job-name=BENTHIC
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=debug
#
# One Python script of the repository: sbatch python.sbatch experiments/<script>.py [arguments].
# Submitted by launch.sh, which sets the job name, logs and, if needed, the time and resources.
#
# ----
# Main
# ----
module purge
source ~/miniconda3/etc/profile.d/conda.sh
conda activate benthic

cd "${SLURM_SUBMIT_DIR}/../.."  # root of the repository (launch.sh submits from cluster/jobs)
python "$@" --threads ${SLURM_CPUS_PER_TASK}
