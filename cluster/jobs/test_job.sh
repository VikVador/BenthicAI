#!/bin/bash
# --------------
# Job parameters
# --------------
#SBATCH --account=bsmfc
#SBATCH --job-name=gpc_final
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --partition=debug
#SBATCH --output=../logs/gpc_final.log
#SBATCH --error=../logs/gpc_final.err
#
# Final evaluation of the frozen GP classifier (and sklearn as reference): one fit on all the
# stations outside test fold 0, evaluated on test fold 0. Run once.
#
# Usage, from cluster/jobs: sbatch test_job.sh
#
# ----
# Main
# ----
module purge
source ~/miniconda3/etc/profile.d/conda.sh
conda activate benthic

mkdir -p ~/BenthicAI/cluster/logs
cd ~/BenthicAI
python experiments/run_gp_classifier.py \
    --threads ${SLURM_CPUS_PER_TASK} \
    --models sklearn classifier \
    --share_kernel trait \
    --priors \
    --outputscale_prior_type exponential \
    --final \
    --wandb_mode online \
    -o gpc_final
