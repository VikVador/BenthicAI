#!/bin/bash
# Exact copy of the HR run files used by experiments/build_run_features.py, from /CECI (not mounted on the
# compute nodes) to FOLDER_HR_RUNS of benthic/config on /gpfs: data_daily, data_monthly and
# decadal_stats/stats_month of ECE_hist (2008-2018) and of ECE_ssp126 / ECE_ssp585 (2040-2050, 2090-2100).
# Nothing else (no .bak, no old/, no other run). About 9.4 GB. Run it on the login node (where /CECI is
# mounted), from anywhere:  bash cluster/jobs/copy_hr_runs.sh
SRC=/CECI/proj/uliege/mastdata/Macrobenthos_BS/climate_projections_HR_daily_NWS/v1
DST=/gpfs/projects/acad/bsmfc/benthicAI/datasets/projections/climate_projections_HR_daily_NWS/v1

copy() {  # scenario period
    mkdir -p "${DST}/$1/decadal_stats"
    rsync -av "${SRC}/$1/data_daily_$2.nc" "${SRC}/$1/data_monthly_$2.nc" "${DST}/$1/"
    rsync -av "${SRC}/$1/decadal_stats/stats_month_$2.nc" "${DST}/$1/decadal_stats/"
}
copy ECE_hist 2008-2018
for scenario in ECE_ssp126 ECE_ssp585; do
    for period in 2040-2050 2090-2100; do
        copy ${scenario} ${period}
    done
done
echo "Done. Check: du -sh ${DST}/ECE_*/data_daily_*.nc"
