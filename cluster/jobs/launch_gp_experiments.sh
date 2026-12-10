#!/bin/bash
# Submits the GP classifier experiments in parallel, one Slurm job each.
# Each changes one thing with respect to gpc_priors (--share_kernel trait --priors, width 0.5).
#
# Usage, from anywhere: bash cluster/jobs/launch_gp_experiments.sh
# If the compute nodes cannot reach the internet, set WANDB_MODE=offline and afterwards run
# "wandb sync wandb/offline-run-*" from the login node.

WANDB_MODE=online
BASE="--share_kernel trait --priors --wandb_mode ${WANDB_MODE}"

# Same inputs as DATASET_INPUT_FEATURES, with bathymetry instead of vosaline_mean
DEPTH_FEATURES="gravel mud_sand_ratio bathymetry votemper_mean votemper_min dox_mean dox_min dox_std sCSED_mean botfluxPOC_mean par_mean"

cd "$(dirname "$0")"
mkdir -p ../logs

submit() {
    local name=$1
    shift
    sbatch --job-name="${name}" --output="../logs/${name}.log" --error="../logs/${name}.err" gp_classifier.sbatch ${BASE} -o "${name}" "$@"
}

# 1. Exponential amplitude prior (allows flat functions), with sklearn as fresh reference, and its shuffle check
submit gpc_exp                --models sklearn classifier --outputscale_prior_type exponential
submit gpc_exp_shuffle        --models sklearn classifier --outputscale_prior_type exponential --shuffle

# 2. Depth instead of salinity (same folds: identical input groups)
submit gpc_depth              --models classifier --features ${DEPTH_FEATURES}

# 3. Student-t likelihood for log(total abundance), only abundance changes
submit gpc_studentt           --models classifier --abundance_likelihood studentt

# 4. Shuffle check of the stronger prior run (gpc_priors_w03)
submit gpc_priors_w03_shuffle --models classifier --prior_width 0.3 --shuffle

squeue --me
