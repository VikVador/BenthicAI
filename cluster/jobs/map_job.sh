#!/bin/bash
# --------------
# Job parameters
# --------------
#SBATCH --account=bsmfc
#SBATCH --job-name=MAP
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=debug
#
# One map of experiments/run_map.py; every argument after this script is passed to it
# (e.g. sbatch map_job.sh -o present.nc, written in FOLDER_MAPS of benthic/config). Submitted by launch_maps.sh.
#
# ----
# Main
# ----
module purge
source ~/miniconda3/etc/profile.d/conda.sh
conda activate benthic

cd ~/BenthicAI
python experiments/run_map.py --threads ${SLURM_CPUS_PER_TASK} "$@"
