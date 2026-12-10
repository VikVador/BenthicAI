#!/bin/bash
# Every computation of the paper, as Slurm jobs (account bsmfc, partition debug: at most 4 running and 20
# submitted jobs per user). Nothing long or multi-core on the login node.
#
# Usage, from anywhere: STAGE=<stage> bash cluster/jobs/launch.sh
#
#   features     Decadal features and sigmas of the 5 periods of the HR run (build_run_features.py), written
#                in FOLDER_RUN_FEATURES. Needs the copy of the run on /gpfs (copy_hr_runs.sh, once).
#   cv           Cross-validation of the model on the 15 validation folds, sklearn GP as the reference.
#                NAME=<run name> (default gpc_hr_final). Then: python experiments/cv_scores.py <NAME>
#   test         The frozen model on the 10 outer test folds, each predicted by a model trained on the
#                others (NAME default gpc_hr_final_test). Fold 0 was never used to choose the model.
#   shuffle      Cross-validation with the outputs shuffled across stations (NAME default gpc_hr_final_shuffle):
#                R^2 should be about 0; the training R^2 says how much noise the model can fit.
#   maps         Present and 4 futures, each with its _propagated_decadal version (TAG default final):
#                FOLDER_MAPS/HR_ECE_hist_<TAG>.nc and HR_ECE_<ssp>_<period>_<TAG>.nc.
#   sensitivity  SSP5-8.5 2090-2100, one input group changed at a time (7 maps in FOLDER_MAPS/sensitivity/).
#   depth        Depth test: the model with the depth of the cell as a ninth input, fixed in the future; all
#                inputs, and temperature only (2 maps in FOLDER_MAPS/sensitivity/).
#
# Every stage refuses to overwrite existing results. Commands to run afterwards (login node, light) are in
# docs/HR_MODEL.md, Section 6.

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MAPS=/gpfs/scratch/acad/bsmfc/fadobbat/maps
FUTURES="ECE_ssp126_2040-2050 ECE_ssp126_2090-2100 ECE_ssp585_2040-2050 ECE_ssp585_2090-2100"
FEATURES="votemper_mean votemper_min dox_mean dox_min dox_std sCSED_mean botfluxPOC_mean par_mean"  # MODEL_FEATURES

cd "$(dirname "$0")"
mkdir -p ../logs

# submit <job name> <sbatch options...> -- <script and arguments...>
submit() {
    local name="$1"; shift
    local options=()
    while [ "$1" != "--" ]; do options+=("$1"); shift; done; shift
    sbatch --job-name="${name}" --output="../logs/${name}.log" --error="../logs/${name}.err" "${options[@]}" python.sbatch "$@"
}

cv_run() {  # cv_run <name> <arguments of run_gp_classifier.py...>
    local name="$1"; shift
    [ -e "${ROOT}/${name}_traits.csv" ] && { echo "${name}_traits.csv exists: choose another NAME"; exit 1; }
    submit "${name}" --time=01:50:00 -- experiments/run_gp_classifier.py -o "${name}" "$@"
}

map_run() {  # map_run <output name> <arguments of run_map.py...>
    local name="$1"; shift
    [ -e "${MAPS}/${name}.nc" ] && { echo "${MAPS}/${name}.nc exists: choose another TAG or remove it"; exit 1; }
    submit "map_$(basename "${name}")" --time=02:00:00 -- experiments/run_map.py -o "${name}.nc" "$@"
}

case "${STAGE}" in
features)
    submit run_features --cpus-per-task=1 --time=01:00:00 -- experiments/build_run_features.py
    ;;
cv)
    cv_run "${NAME:-gpc_hr_final}"
    ;;
test)
    cv_run "${NAME:-gpc_hr_final_test}" --test
    ;;
shuffle)
    cv_run "${NAME:-gpc_hr_final_shuffle}" --shuffle
    ;;
maps)
    TAG="${TAG:-final}"
    map_run "HR_ECE_hist_${TAG}" --propagate_sigma decadal --plot total_abundance nn_distance_ratio mess
    for future in ${FUTURES}; do
        map_run "HR_${future}_${TAG}" --input "${future}.nc" --propagate_sigma decadal --plot total_abundance nn_distance_ratio mess
    done
    ;;
sensitivity)
    for only in votemper votemper_mean votemper_min dox sCSED botfluxPOC par; do
        map_run "sensitivity/HR_ECE_ssp585_2090-2100_final_only_${only}" --input ECE_ssp585_2090-2100.nc --delta_only "${only}" --plot
    done
    ;;
depth)
    map_run "sensitivity/HR_ECE_ssp585_2090-2100_final_depth" --input ECE_ssp585_2090-2100.nc --features ${FEATURES} depth --plot
    map_run "sensitivity/HR_ECE_ssp585_2090-2100_final_depth_only_votemper" --input ECE_ssp585_2090-2100.nc --features ${FEATURES} depth \
        --delta_only votemper --plot
    ;;
*)
    echo "Set STAGE to features, cv, test, shuffle, maps, sensitivity or depth (see the header of this file)"
    exit 1
    ;;
esac

squeue --me
