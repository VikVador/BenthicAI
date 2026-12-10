#!/bin/bash
# HR experiments: classifier trained on the present of the HR run (ECE_hist, 2008-2018) and applied to its
# futures (ECE_ssp126 and ECE_ssp585, 2040-2050 and 2090-2100). Only the HR run is used (FOLDER_HR_RUNS of
# benthic/config): decadal features built from its daily data, each with its year-to-year sigma.
#
# Usage, from anywhere: STAGE=<stage> bash cluster/jobs/launch_hr_run.sh
#
#   STAGE=features  1. Decadal features and sigmas of the 5 periods (one debug job, a few minutes per period),
#                      written in FOLDER_RUN_FEATURES. Then step 2, light, from the root of the repository:
#                        python experiments/select_run_features.py      -> run_features_kept.csv
#                      Chosen set: the decadal means only, pruned at |rho| >= 0.9, botfluxPOC_mean in place of
#                      sCSED_mean (rho -0.98); the minima and within-year stds are not inputs, and the
#                      year-to-year sigma of each mean is the input uncertainty.
#   STAGE=cv        3. One cross-validation run (debug, 1h30, same folds as every HR run; sklearn GP as the
#                      reference; lengthscales saved with W&B offline for summarize_lengthscales.py):
#                        NAME=<run name, required>  FEATURES="..." (default run_features_kept.csv)
#                        SIGMA=1|0 (default 1: classifier with the year-to-year input sigma)
#                        INDEX_MODEL=classifier|gaussian|beta (default classifier: model of de, mi, ir, dep)
#                      Refuses to run if <NAME>_traits.csv already exists (no overwriting).
#                      Runs done (7-8 Dec 2026; see docs/GP_CLASSIFIER.md, Section 11):
#                        gpc_hr_sigma, gpc_hr_nosigma  new7 = votemper_mean dox_mean hypoxia_days_log1p poc_mean
#                                                      par_mean botfluxPOC_mean botstress_mean
#                        gpc_hr_old8, gpc_hr_new7_sCSED, gpc_hr_old8_sal  (STAGE=inputs, no sigma)
#                        gpc_hr_old8_hyp               old8 + hypoxia_days_log1p, no sigma
#   STAGE=inputs    3b. The three input tests of 8 Dec (kept to rerun them; their results exist):
#                        gpc_hr_old8       votemper_mean votemper_min dox_mean dox_min dox_std sCSED_mean
#                                          botfluxPOC_mean par_mean,
#                        gpc_hr_new7_sCSED new7 plus sCSED_mean,
#                        gpc_hr_old8_sal   old8 plus vosaline_mean (test only: salinity is not an input), after a
#                                          features job adding salinity to ECE_hist (_salinity.nc).
#   STAGE=maps      4. Maps (debug) of the present and of the 4 futures:
#                        TAG=<name, required>  FEATURES (default run_features_kept.csv)  SIGMA=1|0 (default 1)
#                        INDEX_MODEL (default classifier)
#                        PROPAGATE=none|decadal|yearly (default none): also write <map>_propagated_<choice>.nc, the input
#                        uncertainty propagated through the same model (see run_map_hr.py)
#                      -> FOLDER_MAPS/HR_ECE_hist_<TAG>.nc and HR_ECE_<ssp>_<period>_<TAG>.nc; refuses to run if
#                      HR_ECE_hist_<TAG>.nc exists. Then, from the root:
#                        python experiments/analyze_projections.py --maps /gpfs/scratch/acad/bsmfc/fadobbat/maps/HR_ECE_ssp*_<TAG>.nc -o map_plots/hr_<TAG>_summary.csv
#                        python experiments/plot_projection_summary.py --summary map_plots/hr_<TAG>_summary.csv --resolution HR_trainrun --suffix <TAG>
#                      Maps done (8 Dec): TAG=sigma and TAG=nosigma, with new7.

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BASE="--share_kernel trait --priors --outputscale_prior_type exponential --wandb_mode disabled"
FEATURES="${FEATURES:-$(tail -n +2 "${ROOT}/run_features_kept.csv" 2>/dev/null | tr '\n' ' ')}"

cd "$(dirname "$0")"
mkdir -p ../logs

case "${STAGE}" in
features)
    sbatch run_features_job.sh
    ;;
cv)
    [ -z "${NAME}" ] && { echo "Set NAME (the run name)"; exit 1; }
    [ -z "${FEATURES}" ] && { echo "No features: set FEATURES or write run_features_kept.csv"; exit 1; }
    [ -e "${ROOT}/${NAME}_traits.csv" ] && { echo "${NAME}_traits.csv exists: choose another NAME"; exit 1; }
    SIGMA_FLAG=""; [ "${SIGMA:-1}" = "1" ] && SIGMA_FLAG="--input_sigma"
    echo "CV ${NAME}: ${FEATURES} ${SIGMA_FLAG} --index_model ${INDEX_MODEL:-classifier}"
    sbatch --partition=debug --job-name="${NAME}" --output="../logs/${NAME}.log" --error="../logs/${NAME}.err" \
        gp_classifier.sbatch ${BASE} --models sklearn classifier --wandb_mode offline --log_every 50 \
        -o "${NAME}" --train_run --features ${FEATURES} ${SIGMA_FLAG} --index_model "${INDEX_MODEL:-classifier}"
    ;;
inputs)
    OLD8="votemper_mean votemper_min dox_mean dox_min dox_std sCSED_mean botfluxPOC_mean par_mean"
    NEW7="votemper_mean dox_mean hypoxia_days_log1p poc_mean par_mean botfluxPOC_mean botstress_mean"
    submit_test() {
        local name=$1; shift
        sbatch --partition=debug --job-name="${name}" --output="../logs/${name}.log" --error="../logs/${name}.err" "$@"
    }
    TEST="${BASE} --models sklearn classifier --wandb_mode offline --log_every 50"
    submit_test gpc_hr_old8       gp_classifier.sbatch ${TEST} -o gpc_hr_old8 --train_run --features ${OLD8}
    submit_test gpc_hr_new7_sCSED gp_classifier.sbatch ${TEST} -o gpc_hr_new7_sCSED --train_run --features ${NEW7} sCSED_mean
    FEATURES_JOB=$(sbatch --parsable --output=../logs/run_features_salinity.log --error=../logs/run_features_salinity.err \
        run_features_job.sh --scenarios ECE_hist --salinity)
    echo "Features job with salinity: ${FEATURES_JOB}"
    submit_test gpc_hr_old8_sal --dependency=afterok:${FEATURES_JOB} gp_classifier.sbatch ${TEST} -o gpc_hr_old8_sal \
        --train_run /gpfs/scratch/acad/bsmfc/fadobbat/run_features/ECE_hist_2008-2018_salinity.nc --features ${OLD8} vosaline_mean
    ;;
maps)
    [ -z "${FEATURES}" ] && { echo "No features: run select_run_features.py first or set FEATURES"; exit 1; }
    [ -z "${TAG}" ] && { echo "Set TAG (the suffix of the map names)"; exit 1; }
    [ -e "/gpfs/scratch/acad/bsmfc/fadobbat/maps/HR_ECE_hist_${TAG}.nc" ] && { echo "Maps with TAG=${TAG} exist: choose another TAG"; exit 1; }
    SIGMA_FLAG=""; [ "${SIGMA:-1}" = "1" ] && SIGMA_FLAG="--input_sigma"
    echo "Features: ${FEATURES}  ${SIGMA_FLAG}  tag ${TAG}"
    submit_map() {
        local name=$1; shift
        sbatch --job-name="map_${name}" --output="../logs/map_${name}.log" --error="../logs/map_${name}.err" \
            map_hr_job.sh -o "${name}.nc" --features ${FEATURES} ${SIGMA_FLAG} --index_model "${INDEX_MODEL:-classifier}" --propagate_sigma "${PROPAGATE:-none}" "$@"
    }
    submit_map "HR_ECE_hist_${TAG}"
    for scenario in ssp126 ssp585; do
        for period in 2040-2050 2090-2100; do
            submit_map "HR_ECE_${scenario}_${period}_${TAG}" --input "ECE_${scenario}_${period}.nc"
        done
    done
    ;;
*)
    echo "STAGE=features, cv, inputs or maps (see the header of this script)"; exit 1
    ;;
esac

squeue --me
