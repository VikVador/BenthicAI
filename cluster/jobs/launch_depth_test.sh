#!/bin/bash
# Depth test of the projections: is the projected effect of warming more than a depth gradient?
# At the stations, mean temperature falls with depth (rho -0.82) and winter minimum rises with it (+0.91),
# so a model without depth may use temperature as a stand-in for depth. Here the model also sees depth
# (same inputs as gpc_depth: bathymetry instead of vosaline_mean), and depth stays fixed in the future.
#   - if warming still gives the same changes, temperature carries information beyond depth,
#   - if the changes shrink, they were mostly a depth gradient seen through temperature.
# LR, delta method, POC kept at present, SSP5-8.5 2090-2099, both climate models: all inputs change, and
# temperature only. Compare with the maps without depth (FOLDER_MAPS/LR_* and sensitivity/*_only_votemper).
# 4 jobs on debug (about 5 min each). Outputs in FOLDER_MAPS/depth_test/.
#
# Usage, from anywhere: bash cluster/jobs/launch_depth_test.sh
# Then, from the root of the repository:
#   python experiments/analyze_projections.py --maps /gpfs/scratch/acad/bsmfc/fadobbat/maps/depth_test/*.nc -o map_plots/depth_test_summary.csv
#   python experiments/plot_sensitivity.py --depth_test map_plots/depth_test_summary.csv

PROJ=/gpfs/projects/acad/bsmfc/benthicAI/datasets/projections
DEPTH_FEATURES="gravel mud_sand_ratio bathymetry votemper_mean votemper_min dox_mean dox_min dox_std sCSED_mean botfluxPOC_mean par_mean"

cd "$(dirname "$0")"
mkdir -p ../logs

for model in ECE MPI; do
    run="${PROJ}/climate_projections_LR_daily_NWS/v1/${model}_ssp585"
    for only in all votemper; do
        name="LR_${model}_ssp585_2090-2099_delta_pocpresent_depthmodel"
        extra=""
        if [ "${only}" != "all" ]; then
            name="${name}_only_${only}"
            extra="--delta_only ${only}"
        fi
        sbatch --job-name="depth_${model}_${only}" --output="../logs/depth_${name}.log" --error="../logs/depth_${name}.err" \
            map_job.sh -o "depth_test/${name}.nc" --plot --features ${DEPTH_FEATURES} \
            --input "${run}/clim_dayofyear_2090-2099.nc" --present "${run}/clim_dayofyear_2008-2018.nc" \
            --poc present ${extra}
    done
done

squeue --me
