#!/bin/bash
# Submits the maps of the frozen GP classifier, one Slurm job each (outputs in FOLDER_MAPS of
# benthic/config, on scratch):
#   - present: hindcast climatology 2008-2018 (test.zarr),
#   - HR runs, raw inputs (option C, compared with the hindcast directly),
#   (HR runs trained on their own present period, ECE_hist: launch_hr_run.sh)
#   - LR runs, delta method (option A, with the present 2008-2018 of the same run).
# botfluxPOC of the runs is kept at its present value (--poc present, see run_map.py), and for
# the LR runs at 2090-2099 also with its relative change (--poc ratio) to compare. 17 jobs, 4 at once
# on debug.
#
# Usage, from anywhere: bash cluster/jobs/launch_maps.sh
# Without the present map (already done): PRESENT=0 bash cluster/jobs/launch_maps.sh
# Only the LR maps: PRESENT=0 HR=0 bash cluster/jobs/launch_maps.sh
#
# /CECI is not mounted on the compute nodes, so the climatologies of the runs are read from a copy
# on /gpfs (same folder structure), made once from the login node with:
#   rsync -av --include="*/" --include="clim_dayofyear_*.nc" --exclude="*" /CECI/proj/uliege/mastdata/Macrobenthos_BS/climate_projections_{HR,LR}_daily_NWS /gpfs/projects/acad/bsmfc/benthicAI/datasets/projections/

PROJ=/gpfs/projects/acad/bsmfc/benthicAI/datasets/projections

cd "$(dirname "$0")"
mkdir -p ../logs

submit() {
    local name=$1
    shift
    sbatch --job-name="map_${name}" --output="../logs/map_${name}.log" --error="../logs/map_${name}.err" map_job.sh -o "${name}.nc" "$@"
}

# Present
[ "${PRESENT:-1}" = "1" ] && submit present

# HR, raw inputs (option C)
[ "${HR:-1}" = "1" ] && for scenario in ssp126 ssp585; do
    for period in 2040-2050 2090-2100; do
        submit "HR_ECE_${scenario}_${period}_raw" --input "${PROJ}/climate_projections_HR_daily_NWS/v1/ECE_${scenario}/clim_dayofyear_${period}.nc"
    done
done

# LR, delta method (option A), POC flux kept at present or with its relative change
[ "${LR:-1}" = "1" ] && for model in ECE MPI; do
    for scenario in ssp126 ssp585; do
        for period in 2040-2050 2090-2099; do
            run="${PROJ}/climate_projections_LR_daily_NWS/v1/${model}_${scenario}"
            # The relative change of POC flux only at the end of the century (debug: at most 20 jobs submitted)
            pocs="present"
            [ "${period}" = "2090-2099" ] && pocs="present ratio"
            for poc in ${pocs}; do
                submit "LR_${model}_${scenario}_${period}_delta_poc${poc}" --input "${run}/clim_dayofyear_${period}.nc" --present "${run}/clim_dayofyear_2008-2018.nc" --poc ${poc}
            done
        done
    done
done

squeue --me
