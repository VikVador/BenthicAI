#!/bin/bash
# Sensitivity test of the projections: which input drives the projected change?
# LR, delta method, POC kept at present, SSP5-8.5 2090-2099, both climate models. Each map applies
# the projected change to ONE input group only (run_map.py --delta_only), the others stay at present:
#   - votemper (mean and winter min), dox (mean, min, std), vosaline, sCSED, par,
#   - and temperature split into votemper_mean and votemper_min (the min leaves the training range).
# Compare with the full maps LR_<model>_ssp585_2090-2099_delta_pocpresent.nc.
# 14 jobs on debug (4 run at once, about 5 min each). Outputs in FOLDER_MAPS/sensitivity/.
#
# Usage, from anywhere: bash cluster/jobs/launch_sensitivity.sh
# Then, from the root of the repository:
#   python experiments/analyze_projections.py --maps /gpfs/scratch/acad/bsmfc/fadobbat/maps/sensitivity/*.nc -o map_plots/sensitivity_summary.csv

PROJ=/gpfs/projects/acad/bsmfc/benthicAI/datasets/projections

cd "$(dirname "$0")"
mkdir -p ../logs

for model in ECE MPI; do
    run="${PROJ}/climate_projections_LR_daily_NWS/v1/${model}_ssp585"
    for only in votemper dox vosaline sCSED par votemper_mean votemper_min; do
        name="LR_${model}_ssp585_2090-2099_delta_pocpresent_only_${only}"
        sbatch --job-name="sens_${model}_${only}" --output="../logs/sens_${name}.log" --error="../logs/sens_${name}.err" \
            map_job.sh -o "sensitivity/${name}.nc" --plot \
            --input "${run}/clim_dayofyear_2090-2099.nc" --present "${run}/clim_dayofyear_2008-2018.nc" \
            --poc present --delta_only ${only}
    done
done

squeue --me
