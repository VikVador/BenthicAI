# GP classifier for benthic traits: project notes

Mapping the functional traits of the macrobenthos of the NW Black Sea shelf, in the present and under climate
projections, with one Gaussian-process classifier per trait. This file records what was done, why, how to rerun
it, and what is left to do (state on 8 December 2026; first written 30 October). **For the model in use, read
[HR_MODEL.md](HR_MODEL.md);** this file is the lab notebook with every experiment. **The model trained on the HR
run (December) is in [Section 11](#11-model-trained-on-the-hr-run-december-2026);** Sections 1–10 describe the
hindcast-trained model.

**Contents**

1. [In one page](#1-in-one-page)
2. [Working on the cluster](#2-working-on-the-cluster)
3. [Data and preprocessing](#3-data-and-preprocessing)
4. [Evaluation protocol](#4-evaluation-protocol)
5. [Method: the GP classifier](#5-method-the-gp-classifier)
6. [How we got there: experiments and decisions](#6-how-we-got-there-experiments-and-decisions)
7. [Results](#7-results)
8. [Maps: present and projections](#8-maps-present-and-projections)
9. [Next steps](#9-next-steps)
10. [File index](#10-file-index)
11. [Model trained on the HR run (December 2026)](#11-model-trained-on-the-hr-run-december-2026)

---

## 1. In one page

- **Data.** 193 stations of the NW shelf (2008–2017), 146 distinct input vectors. 55 outputs grouped into 16
  traits plus total abundance. 11 inputs: annual statistics of the BAMHBI 2008–2018 bottom climatology, plus
  sediment.
- **Final model.** One variational GP classifier per trait: a softmax of K latent GPs and a soft-label
  multinomial likelihood whose dispersion N is estimated from replicate stations. Total abundance has its own GP
  on log(total). Hyperparameters are MAP estimates with priors: ARD lengthscales shared by the modalities of a
  trait (log-normal prior) and an exponential prior on amplitudes. Command flags:
  `--share_kernel trait --priors --outputscale_prior_type exponential`.
- **Skill** (cross-validation, R² per trait, mean over 3 repetitions):
  - median **0.31** (sklearn GP baseline 0.30); without the 4 effect traits, mean 0.355 vs 0.341;
  - better than sklearn on 12 of 17 traits; reaches about 59% of the noise ceiling on average;
  - best traits: sexuality 0.65, mobility 0.52, offspring development 0.45, life span 0.41;
  - weakest: feeding type and de (about 0.21), abundance 0.25.
- **Honesty checks.** The shuffle test gives training R² 0.019 on pure noise (sklearn 0.030). 90% intervals cover
  about 90% of stations (93% on the test fold).
- **Drivers.** Bottom oxygen (`dox_mean`) and POC flux are the most-used inputs; sediment is ignored. Oxygen keeps
  its importance when depth is added as an input. Oxygen shapes the map **in space**; **in time** (projections) the
  change is driven by temperature, because bias-corrected oxygen barely changes (sensitivity test, Section 8.2).
- **Maps.**
  - Present map: [run_map.py](../experiments/run_map.py), output `maps/present.nc`. Physically plausible and
    consistent with Chevalier et al. (2025).
  - Projections: HR runs (raw inputs) and LR runs (delta method). The direction is defensible: less oxygen leads
    to more opportunists, lower abundance and weaker functions, more so under SSP5-8.5.
  - Bias-corrected LR runs (EC-Earth and MPI agree on all 17 traits) show, under SSP5-8.5 2090, abundance −24 to
    −30% and a decline of epifaunal, immobile, non-mixing taxa and biodeposition (a mussel-bed-like profile).
    Within each trait the loss is mirrored by a gain in shares (surface → 0–5 cm, no mixing → diffusion, immobile
    → slow), but in absolute numbers every group declines; surface and non-mixing taxa about 3× faster.
  - **Sensitivity test (23 Nov):** temperature alone reproduces the whole epifauna / immobile / non-mixing shift
    and most of the abundance decline (−20% of −27%); oxygen adds −8% to abundance and about a third of the de/dep
    decline. The winter minimum temperature, out of range in most cells, drives most of the abundance decline.
  - **Depth test (23 Nov):** with depth as an input and fixed in the future, warming gives almost the same changes
    (epifauna −8.7 vs −9.2 points, abundance −18% vs −21%): the warming effect is **not** a depth gradient seen
    through temperature.
  - Magnitudes are not yet reliable: there's no HR present-day run, and winter temperature leaves the training
    range.
- **Next.**
  1. Read the per-station cross-validation errors (`gpc_exp_pred`).
  2. Nested cross-validation with stratified outer folds, for the headline skill numbers.
  3. HR projections with the delta method once the HR present-day run exists.
  4. Get the paper's gridded maps for a direct comparison, and ask what "abundance" is in the data (Section 7.4).

  Details in [Section 9](#9-next-steps).
- **HR-run model (December, [Section 11](#11-model-trained-on-the-hr-run-december-2026)).** Trained only on the
  HR run's present (ECE_hist 2008–2018, daily data) and applied to its futures, so present and future share the
  run's biases. Decadal features with their year-to-year σ, fed to the GP through an expected (uncertain-input)
  RBF kernel. Final model: the earlier inputs without salinity and sediment (R² 0.285, sklearn 0.293), no σ in training
  (it blurs the minima, −0.02 R²), Beta likelihood for de/mi/ir/dep (calibrated intervals); hypoxia days and
  salinity add nothing. The input uncertainty is propagated at prediction time instead.

---

## 2. Working on the cluster

**Never run anything long or multi-core on the login node.** torch uses every visible core. A 2-minute smoke run
once took about 100 cores. Everything goes through Slurm (account `bsmfc`), and scripts take `--threads`
(default `SLURM_CPUS_PER_TASK`).

| Topic | What to know |
|---|---|
| Python | `source ~/miniconda3/etc/profile.d/conda.sh && conda activate benthic` (or `~/miniconda3/envs/benthic/bin/python`) |
| Partitions | `batch` is often full (hours of queue). `medium` usually starts at once and is used by the experiment jobs. `debug` allows at most 2 h, **4 running and 20 submitted jobs per user**, and is used by map and test jobs. `large`/`xlarge` are not allowed for our account. Check before submitting with `sbatch --test-only -p <partition> <job>`. |
| Storage | **`/CECI` (where the climate projections live) is not mounted on the compute nodes.** Use the copy on `/gpfs/projects/acad/bsmfc/benthicAI/datasets/projections` (see [Section 8.2](#82-projections)). |
| Logs | `cluster/logs/<job name>.log` and `.err` |
| Results | CSV files are written at the root of the repository, named after `-o`. **NetCDF maps and their figures go to scratch**: `FOLDER_MAPS` = `/gpfs/scratch/acad/bsmfc/fadobbat/maps/` (set in `benthic/config/__init__.py`), written `maps/` in this file. Scratch is not backed up and may be cleaned by the cluster: keep the final maps elsewhere too. **The figures to look at** (PNGs, summary CSVs) are kept in the repository in `map_plots/` (moved from scratch on 23 Nov; see Section 10). |
| W&B | team `benthicAI`, project `GP-Classifier`. Each fold is a run grouped by `-o`. Local copies are in `wandb/`, which `summarize_lengthscales.py` reads. If compute nodes lack internet, use `--wandb_mode offline` then `wandb sync wandb/offline-run-*`. |
| Speed | The classifier takes about 2 min per fold on 4 CPUs (fit on about 150 stations, 500 Adam steps); sklearn takes about 2 s. A 15-fold run takes about 35 min; a map takes about 4 min. |

**Job files** (in `cluster/jobs/`, submit from that folder):

| File | Purpose |
|---|---|
| [gp_classifier.sbatch](../cluster/jobs/gp_classifier.sbatch) | One run of `run_gp_classifier.py` (partition `medium`, 1h30 since 8 Dec; pass `--time` for longer runs). Arguments after the file name are passed through. |
| [launch_gp_experiments.sh](../cluster/jobs/launch_gp_experiments.sh) | Submits a batch of experiments in parallel. Edit the list for new experiments. |
| [test_job.sh](../cluster/jobs/test_job.sh) | Final evaluation on test fold 0 (`--final`, `debug`) |
| [map_job.sh](../cluster/jobs/map_job.sh) | One map with `run_map.py` (`debug`, 16 GB) |
| [launch_maps.sh](../cluster/jobs/launch_maps.sh) | Submits all maps. `PRESENT=0` skips the present map, `HR=0` skips the HR maps. |
| [launch_sensitivity.sh](../cluster/jobs/launch_sensitivity.sh) | Sensitivity test: 14 LR SSP5-8.5 2090 maps, one input group changed at a time (`maps/sensitivity/`) |
| [launch_depth_test.sh](../cluster/jobs/launch_depth_test.sh) | Depth test: 4 LR SSP5-8.5 2090 maps with the model that also sees depth (`maps/depth_test/`) |
| [launch_hr_run.sh](../cluster/jobs/launch_hr_run.sh) | HR-run model (Section 11): `STAGE=features`, `cv` (`NAME=`, `SIGMA=`), `inputs`, `maps` (`TAG=`); refuses to overwrite existing results. HR CV runs go to `debug`. |
| [run_features_job.sh](../cluster/jobs/run_features_job.sh) | Decadal features and σ of the HR run (`build_run_features.py`, `debug`) |
| [map_hr_job.sh](../cluster/jobs/map_hr_job.sh) | One HR-run map with `run_map_hr.py` (`debug`) |
| [copy_hr_runs.sh](../cluster/jobs/copy_hr_runs.sh) | Copies the HR run files from `/CECI` to `/gpfs` (run on the login node) |

Each map job refits the same model (3–4.5 min) and predicts the LR grid in about 5 s, so batches of maps are
dominated by repeated fits; fitting once and predicting all variants in one job would be about 10× faster.

---

## 3. Data and preprocessing

### 3.1 Sources

| Data | Path | Notes |
|---|---|---|
| Training stations | `PATH_DATASET_TRAIN_VAL` = `/gpfs/projects/acad/bsmfc/benthicAI/datasets/ai/training_validation.zarr` | 193 stations × 365 days of daily climatology for every input, plus the trait outputs and `station_name` |
| Present map inputs | `PATH_DATASET_TEST` = `.../ai/test.zarr` | **Not a test set:** the full model grid (258 × 578, 74,068 wet cells) with the same 11 variables, built from Luc Vandenbulcke's `clim_2008_2018_.nc`. 19,283 cells are ≤ 200 m. |
| Station coordinates | `.../ai/station_coordinates.pt` | (193, 3): lat, lon, depth. Stations span 42.0–46.5°N, 27.5–31.5°E, 8–147 m (NW shelf). |
| Bathymetry, mesh | `.../datasets/model/bathymetry.nc`, `mesh_mask.nc` | Same grid as `test.zarr` |
| Raw trait tables | `.../datasets/raw/` (`effect_mod.txt`, `resp_mod.txt`, `ind_ecol.txt`, `pose_grp.csv`, …) | Origin of the outputs, the same tables as Chevalier et al. |
| Climate projections | `/CECI/proj/mastdata/Macrobenthos_BS/climate_projections_{HR,LR}_daily_NWS/v1/<model>_<ssp>/clim_dayofyear_<period>.nc` | See [Section 8.2](#82-projections) |
| HR run, daily (Section 11) | `FOLDER_HR_RUNS/<ECE_hist, ECE_ssp126, ECE_ssp585>/data_daily_<period>.nc` | Training (ECE_hist 2008–2018) and futures of the HR-run model |

Paths are defined in [benthic/config/__init__.py](../benthic/config/__init__.py).

### 3.2 Outputs (targets)

Defined in [benthic/data/const.py](../benthic/data/const.py): 55 outputs (`DATASET_OUTPUT_VARIABLES`) in three
kinds.

- **Proportion groups** (`OUTPUT_PROPORTION_GROUPS`, 8 traits, modalities sum to 1):
  - body_mass, life_span, sexuality, offspring_development, mobility;
  - feeding_type, substratum_depth_occupancy;
  - posegrp (life-history groups: 1 = episodic, 2 = opportunist, 3 = precocial).
- **Effect groups** (`OUTPUT_EFFECT_GROUPS`, 4 traits, modalities sum to the **station total**, between 2.1 and
  136, the same for the 4 groups of a station):
  - endo_bioconstruction_type, endo_bioconstruction_depth, sediment_mixing_type, ventilation_pumping.
  - Each is modelled as shares (divided by the total) plus the total itself, called `total_abundance`. Its unit
    is that of the trait tables; it's the effect-trait total, not necessarily individuals per m².
- **Independent indices** (`OUTPUT_INDEPENDENT_VARIABLES`): de (biodeposition), mi (biomixing), ir
  (bio-irrigation), dep (deposit feeding). They are min–max scaled to [0, 1] and modelled as two-class
  compositions [v, 1 − v].

Structure checks: `check_output_groups` in [benthic/data/tools.py](../benthic/data/tools.py) verifies the group
sums (tolerance 1e-3) and returns the station totals.

### 3.3 Inputs (features)

- **Feature construction.** `from_zarr_to_numpy` builds annual mean, std, min and max of every time-dependent
  variable over the 365 days. Static variables (bathymetry, gravel, mud_sand_ratio) are used as they are.
  `input_feature_names` gives the column names.
- **Feature selection.**
  - [experiments/run_feature_analysis.py](../experiments/run_feature_analysis.py) measures redundancy; it writes
    `features_correlation.csv` and `features_kept.csv`.
  - Features with |r| ≥ 0.9 were pruned. The kept list is `DATASET_INPUT_FEATURES` in `const.py`, 11 inputs:
    `gravel, mud_sand_ratio, vosaline_mean, votemper_mean, votemper_min, dox_mean, dox_min, dox_std, sCSED_mean, botfluxPOC_mean, par_mean`.
  - `bathymetry` was dropped: r = 0.94 with salinity, −0.81 with oxygen.
  - `botstress_mean` was dropped: r = 0.98 with `botfluxPOC_mean`. So **"POC flux" in this model may partly mean
    bottom stress**.
  - `select_features` and `warn_correlated_features` are in `tools.py`.
- **Standardization.** Inputs are standardized with the training stations' mean and std inside each fit
  (`Statistics` in `tools.py`).

### 3.4 Groups of identical inputs and folds

- **Groups.** Several stations share exactly the same inputs: replicates, or the same model cell.
  `input_groups(X)` in [benthic/data/dataset.py](../benthic/data/dataset.py) labels them: **146 groups** for 193
  stations.
- **Splits.** `get_datasets(..., groups=...)` makes **nested grouped k-fold** splits, so stations of the same group
  are never split between training and evaluation.
  - Outer: `k_test = 10` test folds.
  - Inner: on everything except test fold 0, `r_validation = 3` repetitions × `k_validation = 5` folds, so 15
    validation folds. Seed 1.
- **Checks.** [experiments/check_dataset.py](../experiments/check_dataset.py) checks the outputs, input
  correlations and fold grouping. All checks pass.

### 3.5 Noise ceiling

- **What it is.** [experiments/run_ceiling.py](../experiments/run_ceiling.py) estimates, from the stations with
  identical inputs, the best R² any model of these inputs could reach: `r2_max` per output and per trait, with
  bootstrap intervals (`noise_ceiling` in [benthic/diagnostics/metrics.py](../benthic/diagnostics/metrics.py)).
- **Output.** `ceiling.csv_traits.csv` and `ceiling.csv_outputs.csv`. The odd names come from `-o ceiling.csv`.
- **Caveat.** Replicates usually share campaign, gear and lab, so the ceiling (0.44–0.71 per trait) is
  **optimistic**: part of it is not reachable from environmental inputs.

---

## 4. Evaluation protocol

All in [experiments/run_gp_classifier.py](../experiments/run_gp_classifier.py) and
[experiments/run_multitask_gp.py](../experiments/run_multitask_gp.py), which provides `evaluate`,
`pooled_metrics` and `block_r2`.

**Metrics**
- **R² per trait** (`block_r2`): 1 − SS_res / SS_tot summed over the modalities of the trait. For a composition
  this is a Brier skill score. **This is the main metric.** Effect traits are evaluated as shares, and abundance
  separately.
- **R² per output**: per modality. Effect outputs are counts (share × total), so they mix composition and
  abundance errors.
- **Coverage90**: fraction of stations inside the 90% predictive interval (target 0.90).
- **width90_norm**: interval width divided by the standard deviation of the data. About 3.29 means no knowledge.
- **CRPS** (normalized): a sample-based proper score; lower is better.
- **Training R² next to validation R²**: the memorization gap.

**Pooling.** Validation folds of a repetition are pooled (each station predicted once), then averaged over the 3
repetitions. Train/validation metrics are per fold.

**Shuffle test** (`--shuffle`). Whole output rows are permuted across stations. R² should drop to about 0, and the
training R² on shuffled data measures how much a model can fit pure noise. **This was the key over-fitting
diagnostic.**

**Final test** (`--final`). Train on all 173 stations outside test fold 0 and evaluate on test fold 0 (20
stations). Run once, with the frozen configuration. Results are in [Section 7.3](#73-test-fold-0).

**Monitoring.** With `--wandb_mode online`, each fold logs per-trait learning curves (`<trait>/loss`,
`r2_train`, `r2_val` every `--log_every` steps), final lengthscales (`<trait>/lengthscale/<feature>`) and summary
metrics.

---

## 5. Method: the GP classifier

Code: [experiments/run_gp_classifier.py](../experiments/run_gp_classifier.py) (`fit_classifier`,
`predict_classifier`, `fit_predict_classifier`, `LatentGP`, `SoftLabelLikelihood`).

### 5.1 Why a classifier

Each trait is a **composition**: shares of modalities that sum to 1, a "soft classification" of the community.
Modelling each modality separately (sklearn) can give negative shares or sums ≠ 1. For effect traits converted
to shares, sklearn even gives R² of −3 to −35, because dividing independently predicted counts blows up.

Log-ratio transforms need a zero replacement, which distorts rare modalities. The softmax with a multinomial
likelihood handles zeros naturally: a modality at 0% simply contributes nothing.

### 5.2 Model of one trait (K modalities)

```
f_1(x), …, f_K(x)  ~  independent GPs (constant mean, RBF ARD kernel × amplitude)
q(x) = softmax(f(x))                                  expected composition
log p(p | f) = N · Σ_k p_k log q_k  (+ const)          soft-label multinomial, p = observed shares
```

- **Dispersion N** (`dispersion`). Estimated per trait from the groups of identical inputs:
  Σ Var_within(p_k) = Σ q_k (1 − q_k) / N, capped by `--max_trials` (1000). This tells the model how noisy a
  single station is. Final values, medians over folds:
  - substratum 47, mobility 43, sediment_mixing 43, offspring 40, endo_depth 40, feeding 39;
  - endo_type 35, life_span 32, body_mass 30, posegrp 27, dep 24, ventilation 24, sexuality 22;
  - mi 17, ir 16, de 11.

  A low N means noisy stations.
- **Inference.** Variational (`VariationalELBO`). Inducing points are all distinct training inputs and stay fixed,
  so there is no sparse approximation. The expected log-likelihood is a Monte Carlo average (`--mc_samples` 16).
  Adam, `--lr 0.05`, `--iterations 500`.
- **Abundance.** One GP on standardized log(total) with a Gaussian likelihood.
- **Predictions** (`predict_classifier`):
  - **With noise (default):** samples of q, then multinomial(N, q) / N for the shares and Gaussian noise for
    abundance. These are intervals for an *observed station*, used in all evaluations.
  - **`noise=False`:** samples of q and exp(f) only. That's the uncertainty of the *expected* composition, used
    for the maps.
  - Outputs are reassembled on the original scale (`assemble`).
- **Chunks.** `predict_classifier` samples the latent GPs jointly over the rows given, so maps call it on chunks
  of cells (`--chunk`).

### 5.3 Regularization: the final configuration

| Option | Meaning | Why |
|---|---|---|
| `--share_kernel trait` | The modalities of a trait share their 11 ARD lengthscales; amplitude and mean stay per modality. | 11 instead of 11 × K hyperparameters per trait, so less room to over-fit. |
| `--priors` | Log-normal prior on lengthscales: median √11 ≈ 3.3 on standardized inputs, log-sd `--prior_width` 0.5. Hyperparameters start at the prior median. | Short lengthscales (wiggly functions) must be supported by the data: MAP instead of maximum likelihood. |
| `--outputscale_prior_type exponential` | Exponential prior on each latent's amplitude (variance), mean 1, largest at 0. | Lets a trait become **flat** (predict the mean) when there is no signal. The log-normal amplitude prior centred at 1 forbade that, and created made-up structure on noise. |

Default options kept: `--kernel rbf`, `--abundance_likelihood gaussian`, no `--nugget`, `--trials 0` (N
estimated).

### 5.4 Baseline: sklearn GP

`fit_predict_sklearn` in `run_multitask_gp.py`: one `GaussianProcessRegressor` (ConstantKernel × RBF-ARD +
WhiteKernel) on all 55 standardized outputs with one shared kernel. Kept in every table as the reference.

---

## 6. How we got there: experiments and decisions

In chronological order. Groups (`-o`) refer to the CSVs and W&B groups; only the kept CSVs are still on disk
(see [Section 10](#10-file-index)).

1. **Joint multitask GP** (`run_multitask_gp.py`: ILR log-ratios, ICM / MultitaskKernel, optionally correlated
   noise).
   - Learning traits jointly did **not** help: joint R² was about 0 better or worse than independent.
   - Log-ratios suffer from zero replacement (a trade-off driven by delta).
   - Decision: model each trait independently, as a classifier.
2. **GP classifier, first version** (`gpc_i300`, `gpc_i300_v2`).
   - Close to sklearn: median per-output R² 0.25 vs 0.30.
   - Coverage 0.91, valid compositions, wins on sexuality, de and the effect traits.
3. **Memorization diagnosis.**
   - Training R² was 0.6–0.8, above the ceiling.
   - **Shuffle test:** classifier training R² 0.25 on noise vs sklearn 0.04 (`gpc_shuffle`).
   - W&B curves: validation R² peaks around steps 100–150, then drops.
4. **Shared kernel + learned nugget** (`gpc_shared_nugget`).
   - Partial improvement: shuffle 0.25 → 0.18, gap 0.42 → 0.35.
   - **The nugget collapsed to τ ≈ 0.035 for every trait**, so it was useless: N already absorbs station noise.
   - Dropped.
5. **Priors, log-normal amplitude** (`gpc_priors`).
   - Validation improved (median per-output 0.284) and the gap shrank to 0.24.
   - **But the shuffle validation R² got worse (−0.10).** On noise the amplitude prior forced made-up structure.
6. **Prior width 0.3** (`gpc_priors_w03`): no gain (Δ −0.005), and the shuffle was worse. Kept width 0.5.
7. **Exponential amplitude prior** (`gpc_exp`, `gpc_exp_shuffle`), the **final model**.
   - Shuffle training R² 0.019 (sklearn 0.030); shuffle validation −0.031 (sklearn −0.016).
   - Real data: −0.01 vs log-normal, which is within Monte Carlo noise (about ±0.01 per trait between runs).
8. **Depth instead of salinity** (`gpc_depth`, same folds).
   - Overall neutral; abundance +0.027.
   - **Oxygen got *more* important** (rank 1, top 3 in 15 of 17 traits); depth stays mid-table.
   - Kept salinity, because it changes in the future scenarios.
9. **Student-t likelihood for abundance** (`gpc_studentt`).
   - Failed: exp of heavy-tailed samples has an infinite mean, so R² was −44,000.
   - Quantile scores showed no gain either. Dropped.
10. **Final test on fold 0** (`gpc_final`): see [Section 7.3](#73-test-fold-0).

---

## 7. Results

Numbers are synthetic summaries; the source CSVs are given for each table.

### 7.1 Cross-validation of the final model (`gpc_exp_traits.csv`)

R² per trait, mean over 3 repetitions:

| Trait | Ceiling | sklearn | Classifier | Classifier wins |
|---|---|---|---|---|
| sexuality | 0.71 | 0.56 | **0.65** | 3/3 |
| mobility | 0.68 | 0.49 | **0.52** | 3/3 |
| offspring_development | 0.66 | 0.41 | **0.45** | 3/3 |
| life_span | 0.52 | 0.39 | **0.41** | 3/3 |
| dep | 0.56 | 0.33 | **0.37** | 3/3 |
| body_mass | 0.56 | 0.35 | 0.36 | 1/3 |
| sediment_mixing_type | 0.62 | (−9.9) | 0.34 | 3/3 |
| ir | 0.60 | **0.38** | 0.34 | 0/3 |
| ventilation_pumping | 0.48 | (−34.9) | 0.31 | 3/3 |
| mi | 0.60 | 0.31 | 0.30 | 2/3 |
| substratum_depth_occupancy | 0.44 | 0.30 | 0.28 | 0/3 |
| posegrp | 0.56 | 0.28 | 0.27 | 0/3 |
| endo_bioconstruction_depth | 0.48 | (−20.0) | 0.25 | 3/3 |
| total_abundance | 0.61 | 0.25 | 0.25 | 2/3 |
| endo_bioconstruction_type | 0.48 | (−2.8) | 0.22 | 3/3 |
| feeding_type | 0.54 | 0.19 | 0.21 | 3/3 |
| de | 0.57 | 0.20 | 0.21 | 2/3 |

Values in brackets are sklearn's effect traits converted to shares (an artifact of dividing independent counts,
see [Section 5.1](#51-why-a-classifier)).

- **Aggregates per trait:** median 0.314 (sklearn 0.297). Without the effect traits: mean 0.355 vs 0.341, median
  0.340 vs 0.329.
- **Per output** (`gpc_exp_outputs.csv`): median 0.271 vs sklearn 0.306. The whole gap is in the **effect
  counts**: on the 16 effect outputs the classifier gets 0.259 vs 0.292 and wins only 1 of 16. Without them, the
  two models tie at 0.30.
  - Reason: counts = share × abundance, and the classifier multiplies two predictions. **For mapping,
    report shares and abundance separately.**
- **Overall:** coverage 0.903, CRPS 0.434 (sklearn 0.440), training R² median 0.571 (sklearn 0.665).
- **Shuffle** (`gpc_exp_shuffle_*`): training R² 0.019, validation −0.031.

### 7.2 Which inputs matter

Source: `python experiments/summarize_lengthscales.py gpc_exp`. A short lengthscale means the input is used.

| Input | Median rank (1 = most used) | Traits with it in the top 3 |
|---|---|---|
| dox_mean | 2 | 11 |
| botfluxPOC_mean | 2 | 12 |
| votemper_mean | 4 | 5 |
| sCSED_mean | 4 | 7 |
| par_mean | 5 | 4 |
| votemper_min, vosaline_mean | 5 | 2 |
| dox_std, dox_min | 7–8 | 0–2 |
| mud_sand_ratio, gravel | 10–11 | **0** (ignored) |

- **Well-predicted traits use smooth functions:** validation R² correlates with the median lengthscale at +0.54.
  Poorly predicted traits (feeding, de) reach for short lengthscales, which looks like fitting noise.
- **Sediment is ignored everywhere.** That's surprising for benthos. The values may be coarse interpolated
  products; this hasn't been checked.
- **Oxygen as a driver.** The depth test (`gpc_depth`) supports oxygen as a driver rather than a stand-in for
  depth. It's still correlational, though: everything comes from comparing stations (space-for-time).

### 7.3 Test fold 0

Source: `gpc_final_*`, from `cluster/jobs/test_job.sh`.

- **Per-trait R²:** median **0.22** for the classifier vs 0.13 for sklearn (classifier better on 9 of 17).
  Coverage 0.93.
- **Why lower than cross-validation.** The fold is unusually **homogeneous**:
  - 11 of its 20 stations are `MFSD_ZB` stations; the rest come from Constanța and Mangalia;
  - depth 13–96 m, and none of the Danube extremes;
  - trait variance is 11–60% of the full dataset's (sexuality only 11%).

  Measured against the spread of all stations, the same errors give a skill of about 0.56 for both models. That
  metric was chosen *after* seeing the result, so use it as an explanation, not as a headline.
- **Conclusion:** no sign of more over-fitting than in cross-validation. A single fold of 20 stations is a weak
  test, so we decided on nested cross-validation ([Section 9](#9-next-steps)). **Do not resample test fold 0
  until it looks better.**

### 7.4 Comparison with Chevalier et al. (2025)

Chevalier et al., *Sci. Rep.* 15:39076: the same stations and inputs, mapped with a neural network.

- **Visual comparison of the present map with their Figs. 8–11:**
  - `python experiments/plot_paper_figures.py` writes `maps/paper_fig{8,9,10,11}_*.png`.
  - Large-scale patterns agree: opportunists and lecithotrophs at the hypoxic shelf edge; episodic species in
    the south and NE; precocial at intermediate depth; bio-irrigation in a coastal band; deposit feeding
    everywhere except deep.
  - Differences:
    - **Effect traits at the shelf edge:** theirs are absolute (density-weighted) values, ours are shares. Our
      shares there rest on near-zero abundance; they should be masked or shown next to abundance.
    - **Biodeposition hotspot near the Dnieper:** weaker in ours.
    - **Ours is smoother and less extreme:** planktotrophic max 0.45 vs 0.72.
- **Their saved maps** (`/gpfs/home/acad/ulg-mast/lvandenb/traits/results/`) are for **another trait set**
  (FunctCompoBIOT), not our traits.
  - `python experiments/compare_chevalier.py` computes spatial Spearman correlations over the NW shelf: their
    bioturbation and bio-irrigation potentials vs our mi, ir, de and abundance give **0.3–0.5**.
  - **Their own NN and GPR maps agree only at 0.53–0.55**, so our agreement with them is nearly as high as their
    methods' agreement with each other.
  - Modality-level comparisons are meaningless: different classification systems.
- **They have no abundance map.** Their maps are Figs. 8–11 only; density is used to weight traits (relative for
  response traits, absolute for effect traits), never mapped on its own. Our abundance map can't be checked
  against them.
- **What "abundance" is in our data — to confirm.** Their methods say densities (ind. m⁻²) "were log10 (x + 1)
  transformed". If `effect_mod.txt` was built from these, our total abundance (2–136 across stations) is a
  **sum over species of log10(density + 1)**, mixing richness and density, not individuals per m². Then
  "abundance −24 to −30%" means a lower sum of log-densities, not 24–30% fewer animals. Ask Chevalier or
  Vandenbulcke.

### 7.5 Observed stations vs the map

- **In-sample** (`python experiments/plot_station_comparison.py`, outputs in `map_plots/stations/`): the present
  map at the nearest cell (median 1 km) against the observed stations. R² 0.45–0.78 for the main modalities
  (abundance 0.78 in log10, 0.57 linear). The map's spread is only 55–60% of the observed spread for immobile,
  epifauna, opportunists and de: **the map smooths**. The map is fitted on these stations, so this is not skill.
- **Out-of-sample = the cross-validation.** Station inputs and the inputs of their map cell are identical (ocean
  inputs correlate 0.996–1.000; sediment 0.78–0.87, ignored by the model), so a station's cross-validated
  prediction *is* the value the map would show there without that station. The skill of the map is therefore the
  cross-validation skill (Section 7.1).
- **Where the errors are.** `run_gp_classifier.py` now also writes `<name>_predictions.csv` (out-of-fold
  prediction per station, with location and depth). Rerun of the final model as `gpc_exp_pred` (job 17134381,
  submitted 23 Nov); then `python experiments/plot_station_comparison.py --predictions gpc_exp_pred_predictions.csv`
  maps the errors and correlates them with depth, latitude and longitude. Abundance is scored in log10 there,
  so its R² will look higher than the linear 0.25 of Section 7.1. Only the 173 stations outside test fold 0 get an error.

**How the per-trait R² is computed** (`block_r2` in `run_multitask_gp.py`): the five validation folds of a
repetition are pooled (each station once), then R² = 1 − Σ(errors²) / Σ(deviations from the modality mean²),
both summed over all stations *and all modalities* of the trait. Modalities therefore weigh by their variance;
it is not the mean of the per-modality R². "Wins 3/3" counts the repetitions where the classifier beats sklearn.

---

## 8. Maps: present and projections

Code: [experiments/run_map.py](../experiments/run_map.py). Jobs: [launch_maps.sh](../cluster/jobs/launch_maps.sh)
and [map_job.sh](../cluster/jobs/map_job.sh). Output: `<name>.nc` plus quick-look PNGs in `FOLDER_MAPS`
(`/gpfs/scratch/acad/bsmfc/fadobbat/maps/`; `-o` is relative to it unless absolute).

**What `run_map.py` does**
1. Fits the frozen classifier on **all 193 stations** (about 3 min).
2. Builds the inputs of every bottom cell shallower than `--max_depth` (200 m). All inputs are bottom values, so
   each map cell is one water column.
3. Predicts in chunks without station noise (`noise=False`).

**Variables in each NetCDF** (dims `y, x`, coordinates `lat, lon`)

| Variable | Meaning |
|---|---|
| `<output>`, `<output>_q05`, `<output>_q95` | Mean and 90% interval of the *expected* value for all 55 outputs: the uncertainty of the model, without the scatter between stations. |
| `<effect modality>_share` (+ q05/q95) | Effect traits as shares |
| `total_abundance` (+ q05/q95) | Abundance (map it separately from the shares) |
| `n_outside_range` | Number of inputs outside the [min, max] of the stations |
| `nn_distance_ratio` | Distance in standardized input space to the **nearest training station**, divided by the median nearest-neighbour distance between stations. About 1 means interpolation; 2–3 means somewhat outside; much more than 3 means extrapolation, where the GP falls back to the mean with wide intervals. |
| `input_<feature>` | Inputs actually used |
| `present_*`, `change_*` (+ `_q05`, `_q95`, `_p_increase`), projections only | Present prediction on the same grid, and change = future − present. Both are sampled jointly, so the interval of the change is meaningful. `_p_increase` is the probability that the change is positive. |

PNG names are `<map>_<variable>.png`. For example, `HR_ECE_ssp585_2090-2100_raw_nn_distance_ratio.png` is the
extrapolation layer of the HR raw SSP5-8.5 2090 map. Choose variables with `--plot`.

**Interval size.** In the stations' area, the main modalities have about ±5–7 percentage points (90%) and
abundance about ±22%. **Compare the interval with the range of values across the map:**
- gonochorism ranges 0.47–0.89 with ±0.05, so its pattern is clearly resolved;
- feeding_type_de ranges 0.40–0.60 with ±0.07, so its pattern is only weakly resolved.

### 8.1 Present (`maps/present.nc`)

- **Grid:** `test.zarr`, the whole Black Sea, 19,283 bottom cells ≤ 200 m.
- **Plausibility.** Abundance peaks on the mid-shelf (25–50 m) and falls to about 0 at the anoxic shelf edge,
  learned from oxygen.
- **Extrapolation:**

| Area | Cells with every input in range | Median `nn_distance_ratio` |
|---|---|---|
| Stations' box (42–46.5°N, 27.5–31.5°E) | 92% | 1.1 |
| NW shelf | 82% | 1.5 |
| Rest of the basin | 49% | 2.2 |

  **Show only the NW shelf.** The coastline, the Danube delta and the Dnieper–Bug estuary are extrapolation
  (ratio 10–20).

### 8.2 Projections

**Data.** In `/CECI/proj/mastdata/Macrobenthos_BS/`, copied to `/gpfs/projects/acad/bsmfc/benthicAI/datasets/projections/`
because `/CECI` is not visible from compute nodes. The command is in the header of `launch_maps.sh`.

| Setup | Grid | Climate models | Scenarios | Periods | Present-day run of the same setup |
|---|---|---|---|---|---|
| HR (`climate_projections_HR_daily_NWS/v1`) | 215 × 245, NW shelf only, 14,613 bottom cells | EC-Earth | SSP1-2.6, SSP5-8.5 | 2040–2050, 2090–2100 | `ECE_hist` 2008–2018 (available since December; used by the model of Section 11) |
| LR (`climate_projections_LR_daily_NWS/v1`) | 44 × 80, 377 cells | EC-Earth, MPI | SSP1-2.6, SSP5-8.5 | 2040–2050, 2090–2099 | `clim_dayofyear_2008-2018.nc` for each model and scenario |

Files used: `clim_dayofyear_<period>.nc`, a daily climatology (366 days) of bottom variables named
`votemper_bottom_mean`, `DOX_bottom_mean`, `sCSED_mean`, `botfluxPOC_mean`, … (mapping in
`PROJECTION_VARIABLES` in `run_map.py`). Annual statistics are computed over the daily means, as for the
stations. Gravel and mud/sand are taken from the nearest hindcast cell, since they don't change.

**Input options of `run_map.py`**

- **Raw inputs** (option C, `--input` only): the run's own values. They **include the run's bias** compared with
  the reanalysis the model was trained on.
- **Delta method** (option A, `--input` and `--present`): hindcast feature + (run future − run present). This
  removes the bias. Only available for LR.
- **`--poc`.** The runs' `botfluxPOC` is **negative and about 20× larger** than in the hindcast: another
  definition or sign convention, still to be asked. Choices:
  - `present` (default): POC flux kept at today's value;
  - `ratio`: hindcast × future/present of the run; needs `--present`;
  - `raw`: the run's value, out of range almost everywhere.

  `ratio` vs `present` gave nearly identical results, so **POC does not drive the conclusions**.
- **`--delta_only <variables or features>`** (sensitivity test): only the listed inputs (e.g. `votemper`, `dox`,
  or a single feature such as `votemper_min`) take their projected value; all others stay at present.
- Static inputs (gravel, mud/sand and, if used, bathymetry) are always taken from the hindcast, never from the
  run's own grid, so they don't change between present and future.

**Analysis.** [experiments/analyze_projections.py](../experiments/analyze_projections.py) writes
`maps/projections_summary.csv` (copy kept in `map_plots/`; pass `-o` to write elsewhere): per map and output, the
mean present value, the mean change, and the share of cells with a confident increase or decrease (`p_increase`
above 0.9 or below 0.1). It also reports the share of cells with every input in range.

**Figures** (in `map_plots/`):
- `projection_heatmap.png`, `projection_top_changes.png` ([plot_projection_summary.py](../experiments/plot_projection_summary.py)):
  every modality × scenario × period × climate model, and the 12 largest changes under SSP5-8.5 2090.
- `paper_projections/` ([plot_paper_figures.py](../experiments/plot_paper_figures.py) `--map ... --field future|change --hatch`):
  the Chevalier Figs. 8–11 layout for LR SSP5-8.5 2090, future values and change (hatched = not confident).
- `sensitivity_attribution.png` ([plot_sensitivity.py](../experiments/plot_sensitivity.py)): the sensitivity test.

**Findings so far**

1. **Raw HR vs hindcast: an offset that can't be separated yet.**
   - The winter oxygen minimum (`dox_min`, median) is 167 in the hindcast, but already **126 in SSP1-2.6 2040**,
     with a *colder* mean temperature (8.3 vs 8.8 °C). By 2090 it's 103 (SSP1-2.6) and 58 (SSP5-8.5).
   - The step from the hindcast to the first period mixes the climate signal with the HR setup's offset from the
     reanalysis. It can't be separated without the HR present-day run.
   - **The raw HR "change since today" is not interpretable as climate change.** Use it as a sensitivity result:
     with that much less oxygen, the shelf turns into today's shelf-edge community (opportunists +0.11,
     lecithotrophic +0.14, homogamy +0.13, abundance −51%).
2. **Offset-free HR signals** (differences within the same model):

   | Change from 2040 to 2090 | SSP1-2.6 | SSP5-8.5 |
   |---|---|---|
   | Winter oxygen minimum | −23 | −28 |
   | Mean temperature | +1.1 °C | +2.2 °C |
   | Abundance | −15% | −26% |
   | Opportunists | +0.02 | +0.03 |
   | Deposit feeding | −0.03 | −0.04 |

   This is the expected direction, stronger under SSP5-8.5. The scenario contrast at the same period is also
   offset-free.
3. **LR, delta method** (rerun on 30 Oct after fixing `clip_physical`, which had clipped `mud_sand_ratio` at 0;
   the fix changed the results by less than 0.01, since the model ignores sediment). Mean change since today over
   the 377 cells:

   | Output (present) | SSP1-2.6 2040 (ECE) | SSP1-2.6 2090 (ECE / MPI) | SSP5-8.5 2090 (ECE / MPI) | Confident cells (SSP5-8.5 2090) |
   |---|---|---|---|---|
   | Abundance (58) | −6 | −7 / −5 | **−18 / −14** (−30 / −24%) | 17–19% |
   | Epifauna share, substratum 0 cm (0.34) | −0.02 | −0.06 / −0.04 | **−0.10 / −0.09** | **67–71%** |
   | Sediment mixing "none" share (0.22) | −0.02 | −0.05 / −0.02 | **−0.10 / −0.08** | **65–69%** |
   | Immobile (0.14) | −0.01 | −0.04 / −0.01 | **−0.06 / −0.05** | **62–75%** |
   | Deposit feeding dep (0.38) | −0.03 | −0.03 / −0.02 | −0.08 / −0.06 | 29–34% |
   | Biodeposition de (0.34) | −0.01 | −0.02 / −0.02 | −0.07 / −0.06 | 22–24% |
   | Bio-irrigation ir (0.32) | −0.02 | −0.01 / −0.02 | −0.03 / −0.03 | 1–2% |
   | Opportunists, homogamy, lecithotrophy | about 0 | about 0 | about 0 to +0.02 | about 0% |

   - **EC-Earth and MPI agree in sign on all 17 traits.** Changes grow with warming (SSP1-2.6 2040 < 2090 <
     SSP5-8.5 2090); EC-Earth changes are a bit larger than MPI's.
   - **A coherent signature:** less epifauna, fewer immobile taxa, fewer non-mixing taxa, less biodeposition and
     lower abundance. That's the profile of epifaunal, immobile suspension feeders such as **mussel beds**, the
     communities Chevalier et al. single out as most vulnerable. The driver is temperature (item 5).
   - **Shares mirror, numbers don't.** Within a trait the loss moves the share to the neighbouring modality
     (surface 0 cm −10 → 0–5 cm +10 points; no mixing −9 → diffusion +9; immobile −6 → slow +5). In absolute
     terms (share × abundance, rough) every group declines: surface about −50%, no mixing about −60%, 0–5 cm and
     diffusion about −15%. **Nothing increases; surface-dwelling, non-mixing taxa decline about 3× faster.**
   - **No opportunist (hypoxia) shift:** the bias-corrected oxygen decline is too small for it.
   - **POC flux doesn't matter:** `--poc ratio` vs `present` differ by less than 0.01, and abundance by about
     1.
4. **Extrapolation.**
   - The only input out of range is **winter temperature** (`votemper_min`): out of range in 86% of HR SSP5-8.5
     2090 cells, and 59–75% of LR SSP5-8.5 cells.
   - The GP flattens beyond the training range, so **warming-driven changes are probably underestimated**. It
     doesn't stop at once, though: the winter minimum still drives most of the abundance decline (item 5).
   - All other inputs stay in range in more than 90% of cells.
5. **Sensitivity test: which input drives the change** (23 Nov; [launch_sensitivity.sh](../cluster/jobs/launch_sensitivity.sh),
   `maps/sensitivity/`, `map_plots/sensitivity_summary.csv`, `sensitivity_attribution.{png,csv}`). LR SSP5-8.5 2090,
   one input group changed at a time, the others at present. In the test, temperature rises by +3.7 °C on
   average for both the mean and the winter minimum. Change since today, mean of EC-Earth and MPI (points;
   abundance in %):

   | Output | All inputs | Temperature only | Mean T only | Winter min T only | Oxygen only | Salinity / sCSED / PAR |
   |---|---|---|---|---|---|---|
   | Surface (0 cm) | −9.4 | **−9.2** | −5.6 | −5.1 | −0.5 | ≤ 1 |
   | No sediment mixing | −8.7 | **−9.3** | −5.4 | −6.6 | −0.3 | ≤ 0.4 |
   | Immobile | −5.7 | **−6.8** | −3.5 | −5.0 | +1.0 | ≤ 0.3 |
   | Life span 10–20 y | −3.1 | **−3.1** | −1.6 | −2.3 | −0.2 | ≤ 0.2 |
   | Deposit feeding (dep) | −6.9 | −4.3 | −1.6 | −3.0 | **−1.7** | sCSED −1.0 |
   | Biodeposition (de) | −6.2 | −3.9 | −0.1 | −3.8 | **−2.2** | about −0.7 each |
   | Abundance | −27% | **−20%** | −5% | **−18%** | **−8%** | sCSED −3% |

   - **The epifauna / immobile / non-mixing / long-lived shift is entirely temperature;** oxygen contributes
     nothing to it.
   - **Abundance is mostly temperature, with a real oxygen share** (−8%). Oxygen also gives about a third of the
     de and dep declines.
   - **Winter minimum ≈ mean temperature for the traits, and much larger for abundance** (−18% vs −5%), although
     it is the out-of-range input: the abundance decline is the least reliable piece in magnitude.
   - **Not additive:** the single effects overshoot the full change by 10–20% (abundance −33% vs −27%). Read them
     as approximate contributions.
   - **Space vs time.** Oxygen is the most-used input in space (Section 7.2), but bias-corrected oxygen barely
     changes in time, while temperature rises by several degrees. How much an input drives a projected change is
     sensitivity × size of its change.
6. **Is "temperature" a stand-in for depth?** At the stations, mean temperature falls with depth (ρ −0.82) and
   winter minimum rises with it (+0.91); depth is not an input of the final model, so a depth gradient (light,
   disturbance, sediment, Danube) could be learned as a temperature effect, and warming would then shift the
   community for the wrong reason. The projection always responds to temperature, so the change in time can't
   tell the two apart.
   - Station correlations: epifauna (0 cm) −0.43 with mean temperature, −0.31 with mean oxygen (more epifauna
     where oxygen is *lower*), +0.36 with depth.
   - Indirect evidence from `gpc_depth` (depth instead of salinity): mean temperature stays among the 3 most-used
     inputs for substratum depth (67% of folds; depth 0%), life span (87%), ventilation (100%); for sediment
     mixing type depth takes over (60%, temperature 20%).
   - Mean and winter temperature are opposite depth proxies (warmer mean = shallower, warmer winter = deeper), yet
     both reduce epifauna: not what a pure depth stand-in would give. For abundance, the winter effect *is*
     consistent with "the shelf looks like the shelf edge".
   - **Depth test** (23 Nov; [launch_depth_test.sh](../cluster/jobs/launch_depth_test.sh), `maps/depth_test/`,
     `map_plots/depth_test_summary.csv`, rows "with depth" in `sensitivity_attribution.png`). Model with the
     `gpc_depth` inputs (bathymetry instead of salinity), depth fixed in the future (51.3 m → 51.3 m on average),
     same temperature change. Mean of EC-Earth and MPI:

     | Output | Temperature only, no depth | Temperature only, with depth | All inputs, no depth | All inputs, with depth |
     |---|---|---|---|---|
     | Surface (0 cm) | −9.2 | **−8.7** | −9.4 | −8.5 |
     | No sediment mixing | −9.3 | **−9.0** | −8.7 | −8.2 |
     | Immobile | −6.8 | **−6.6** | −5.7 | −5.4 |
     | Life span 10–20 y | −3.1 | **−3.0** | −3.1 | −3.1 |
     | Deposit feeding (dep) | −4.3 | −4.3 | −6.9 | −6.2 |
     | Biodeposition (de) | −3.9 | −3.7 | −6.2 | −5.8 |
     | Abundance | −20% | **−18%** | −27% | −23% |

     **Result: the warming effect survives depth.** For the traits it shrinks by 2–6%, for abundance by about
     15%; both climate models agree. Within the data, temperature carries information beyond depth, and the
     projected shift is not a depth gradient relabelled as warming.
     Limits: depth is the main confounder but not the only one (distance to the Danube, sediment type, food
     quality are not controlled), and this is still space-for-time, so it shows the model's temperature effect is
     robust, not that it is causal.

**What can be claimed today**
- **The direction:** under SSP5-8.5, lower abundance and weaker functions; on the bias-corrected LR runs a loss of
  epifaunal, sessile, non-mixing, long-lived taxa (the mussel-bed profile), stronger later and under the higher
  scenario. In the model it is driven by **warming**, not by oxygen, and the warming effect holds when depth is
  controlled for (depth test).
- **Oxygen:** the driver of the spatial pattern today, and of the opportunist shift under the (biased) raw HR
  inputs; after bias correction it changes too little to shift the community, but contributes to the abundance
  decline.
- **The methodological point:** raw climate-run inputs carry a large oxygen offset, so the delta method or a
  same-setup present-day run is essential.
- **With caution:** the bias-corrected LR changes since today, which both climate models agree on. Note the
  coarse grid (377 cells) and the winter warming beyond the training range.
- **Not yet:** HR magnitudes since today; causality of the warming effect beyond what space-for-time can show
  (depth is ruled out as the explanation, other spatial confounders are not).

---

## 9. Next steps

In order of priority.

1. **Read the pending run** (submitted 23 Nov).
   - **Per-station cross-validation errors** (`gpc_exp_pred`, job 17134381 on `medium`): check that
     `gpc_exp_pred_traits.csv` reproduces `gpc_exp_traits.csv` (same seed), then run
     `plot_station_comparison.py --predictions gpc_exp_pred_predictions.csv`. Do errors cluster by depth or area
     (|ρ| > about 0.2)?
   - (Done 23 Nov: the sensitivity test, Section 8.2 item 5 — temperature drives the projected change; and the
     depth test, item 6 — the temperature effect survives depth.)
2. **Nested cross-validation for the headline skill numbers.** Agreed, not yet implemented. Fixed in advance:
   - **Outer folds:** 10, **stratified** by zone × depth band, grouped by identical inputs, seed 1, drawn once.
     - Zones as a starting proposal: Danube area > 44.5°N, central Romanian coast, south.
     - Depth bands: < 30, 30–60, > 60 m.
     - Check stratum counts first: at least about 10 stations each.
   - **Candidate set:** classifier {log-normal, exponential amplitude prior} × {lengthscales per trait, per
     modality}: 4 configurations. sklearn runs alongside as the baseline.
   - **Selection rule:** median per-trait validation R² over the inner folds, redone inside each outer fold.
   - **Reported number:** per-trait outer R² (mean ± sd over the 10 folds), coverage and CRPS, for the selected
     model and sklearn, whatever they are. Old test fold 0 goes to the supplement as the first random check.
   - **To implement:** a stratified grouped split, a script running one outer fold with its inner selection, a
     launcher for 10 jobs on `medium` (about 2 h each), and a collect script.
3. **Superseded (December):** the HR present-day run `ECE_hist` exists, and the model is now trained on it
   directly (Section 11). Original item: HR projections with the delta method once the HR present-day run exists. Ask idrozd, who owns
   `ERA5_hist/` (created 28 Oct): is a 2008–2018 HR run coming, and is it ERA5-driven or GCM-historical?
   Then run `run_map.py --input <HR future> --present <HR present>` and redo the analysis.
4. **Ask about `botfluxPOC`** in the projections (sign and units). The answer decides whether `--poc ratio`
   becomes the default.
5. **Map products.**
   - Mask or fade effect shares where predicted abundance is about 0 (shelf edge).
   - Change maps filtered by `p_increase` and by the extrapolation mask.
   - Limit to the NW shelf.
6. **Ask Séverine Chevalier or Luc Vandenbulcke for the paper's gridded maps** of the shared traits (POSE groups,
   offspring development, substratum depth, de/mi/ir/dep). Then compute an agreement map, with our uncertainty
   overlaid. In the same message, **ask what the effect-trait values and their sum are**: CWMs of raw densities
   or of log10(x + 1) densities? It decides how "abundance" is described ([Section 7.4](#74-comparison-with-chevalier-et-al-2025)).
   Their paper has no abundance map.
7. **Optional improvements:**
   - **Abundance** (R² 0.25, 41% of the ceiling): try inputs for extremes (salinity variability, sCSED maxima,
     days below an oxygen threshold), or depth (+0.03 in `gpc_depth`).
   - **Sediment:** check the spread of gravel and mud/sand across the stations, and how it was produced.
8. **Housekeeping.**
   - Delete the superseded CSVs (the command is in the conversation of 30 Oct; it wasn't run):
     `rm gpc_i300_*.csv gpc_priors_w03_shuffle_*.csv gpc_shared_nugget_*.csv gpc_shuffle_*.csv gpc_smoke_*.csv gpc_studentt_*.csv mtgp_*.csv multitask_gp*.csv`
   - **Commit** the code not yet in git: `experiments/run_map.py`, `analyze_projections.py`,
     `summarize_lengthscales.py`, `compare_chevalier.py`, `plot_paper_figures.py`, `plot_station_comparison.py`,
     `plot_projection_summary.py`, `plot_sensitivity.py`, the changes to `run_gp_classifier.py` (fit/predict split,
     `--final`, priors options, `--features`, `--abundance_likelihood`, `_predictions.csv`), `cluster/jobs/*.sh`,
     `*.sbatch`, and this file.
   - Don't commit `cluster/logs/` or the CSVs; add them to `.gitignore`. The maps are on scratch, outside the
     repository. Decide whether `map_plots/` is committed (figures for the paper) or ignored.
   - Optionally, let `run_map.py` fit once and predict several variants (sensitivity runs refit the same model
     14 times).

---

## 10. File index

**Code**

| File | Role |
|---|---|
| [benthic/config/__init__.py](../benthic/config/__init__.py) | Data paths |
| [benthic/data/const.py](../benthic/data/const.py) | Inputs (`DATASET_INPUT_VARIABLES`, `DATASET_INPUT_FEATURES`) and outputs (groups) |
| [benthic/data/tools.py](../benthic/data/tools.py) | Feature construction, selection, `check_output_groups`, `Statistics` |
| [benthic/data/dataset.py](../benthic/data/dataset.py) | `input_groups`, `group_kfold`, `get_datasets` (nested grouped folds) |
| [benthic/diagnostics/metrics.py](../benthic/diagnostics/metrics.py) | `noise_ceiling`, R², bias, RMSE |
| [benthic/diagnostics/plot_debug.py](../benthic/diagnostics/plot_debug.py) | `plot_maps`, used for map quick-looks |
| [experiments/check_dataset.py](../experiments/check_dataset.py) | Checks outputs, input correlation and fold grouping |
| [experiments/run_feature_analysis.py](../experiments/run_feature_analysis.py) | Input redundancy, giving `features_*.csv` |
| [experiments/run_ceiling.py](../experiments/run_ceiling.py) | Noise ceiling, giving `ceiling.csv_*.csv` |
| [experiments/run_multitask_gp.py](../experiments/run_multitask_gp.py) | Multitask GP (abandoned) and the shared evaluation functions and sklearn baseline |
| [experiments/run_gp_classifier.py](../experiments/run_gp_classifier.py) | **The model and its cross-validation**, `--shuffle`, `--final`, W&B |
| [experiments/summarize_lengthscales.py](../experiments/summarize_lengthscales.py) | Input importance from the W&B lengthscales |
| [experiments/run_map.py](../experiments/run_map.py) | **Maps**: present, raw or delta projections |
| [experiments/analyze_projections.py](../experiments/analyze_projections.py) | Summary of the projected changes |
| [experiments/plot_paper_figures.py](../experiments/plot_paper_figures.py) | Any map (present, or a projection's future/change) in the layout of Chevalier Figs. 8–11 |
| [experiments/plot_projection_summary.py](../experiments/plot_projection_summary.py) | Heatmap and top changes of `projections_summary.csv` |
| [experiments/plot_sensitivity.py](../experiments/plot_sensitivity.py) | Attribution of the projected change to its drivers (sensitivity and depth tests) |
| [experiments/plot_station_comparison.py](../experiments/plot_station_comparison.py) | Observed stations vs present map, and maps of the cross-validation errors |
| [experiments/compare_chevalier.py](../experiments/compare_chevalier.py) | Correlation with their saved (other-trait) maps |
| [benthic/data/climate.py](../benthic/data/climate.py) | HR-run variables (`RUN_VARIABLES`), `read_run_features`, `run_station_features` |
| [experiments/build_run_features.py](../experiments/build_run_features.py) | HR-run decadal features and σ (Section 11.2) |
| [experiments/select_run_features.py](../experiments/select_run_features.py) | HR-run input correlations and pruning (Section 11.4) |
| [experiments/run_map_hr.py](../experiments/run_map_hr.py) | **Maps of the HR-run model**, present and futures, with or without σ |
| [experiments/cv_scores.py](../experiments/cv_scores.py) | R² and RMSE per trait and output from `<name>_predictions.csv` |

**Results kept** (at the repository root unless stated otherwise)

| Files | Content |
|---|---|
| `gpc_exp_*.csv` | **Final model**, cross-validation (+ sklearn) |
| `gpc_exp_shuffle_*.csv` | Its shuffle test |
| `gpc_final_*.csv` | Test fold 0 |
| `gpc_priors_*.csv`, `gpc_priors_shuffle_*.csv` | The log-normal-prior version it replaced |
| `gpc_depth_*.csv` | Depth instead of salinity |
| `ceiling.csv_traits.csv`, `ceiling.csv_outputs.csv` | Noise ceiling |
| `features_correlation.csv`, `features_kept.csv` | Feature selection |
| `gpc_exp_pred_*.csv` (pending) | Rerun of the final model with `_predictions.csv` (per-station out-of-fold predictions) |
| `present.nc`, `HR_*.nc`, `LR_*.nc` in `/gpfs/scratch/acad/bsmfc/fadobbat/maps/` | Maps (LR rerun with the fix on 30 Oct) |
| `sensitivity/*.nc`, `depth_test/*.nc` in the same folder | Sensitivity test (14 maps) and depth test (4 maps) |
| `gpc_hr_{sigma,nosigma,old8,new7_sCSED,old8_sal,old8_hyp}_*.csv` | HR-run model, cross-validation (Section 11.5) |
| `run_features_correlation.csv`, `run_features_kept.csv` | HR-run input selection (Section 11.4) |
| `HR_ECE_*_{sigma,nosigma}.nc` in the maps folder; `/gpfs/scratch/acad/bsmfc/fadobbat/run_features/*.nc` | HR-run maps (new7) and features |

**Figures and summaries to look at: `map_plots/`** (in the repository)

| Path | Content |
|---|---|
| `paper_fig{8,9,10,11}_*.png` | Present map in the Chevalier layout |
| `present_*.png`, `low/`, `high/` | Quick-looks (abundance, `nn_distance_ratio`) of the present, LR and HR maps |
| `paper_projections/` | Chevalier layout for LR SSP5-8.5 2090, future and change |
| `projections_summary.csv`, `projection_heatmap.png`, `projection_top_changes.png` | Projection summary |
| `sensitivity_summary.csv`, `depth_test_summary.csv`, `sensitivity_attribution.{png,csv}` | Sensitivity and depth tests |
| `stations/` | Stations vs present map (and, once run, the cross-validation error maps) |
| `hr_{sigma,nosigma}_summary.csv`, `projection_{heatmap,top_changes}_HR_{sigma,nosigma}.png` | HR-run model projections (Section 11.6) |

Quick-looks of the HR-run maps (abundance, `nn_distance_ratio`) are in `maps/` in the repository.

Each experiment writes six CSVs:
- `<group>_outputs.csv`: per output and repetition (R², coverage90, CRPS, width);
- `<group>_traits.csv`: per trait and repetition (R²);
- `<group>_train_outputs.csv`, `<group>_train_traits.csv`: the same on the training stations, per fold;
- `<group>_folds.csv`: seconds per fold;
- `<group>_diagnostics.csv`: per trait and fold, N and the loss.

---

## 11. Model trained on the HR run (December 2026)

A second line of work, separate from Sections 3–8: the classifier is trained **only** on the present of the HR
climate run and applied to the futures of the **same** run, so present and future share the run's biases and
the offset problem of Section 8.2 (item 1) disappears. Nothing else is used: no hindcast (`training_validation.zarr`
inputs, `test.zarr`), no LR runs, no ERA5. Two ideas from a colleague are tested: giving the GP the **uncertainty of
the inputs**, and using **hypoxia days** as an input.

Launcher: [launch_hr_run.sh](../cluster/jobs/launch_hr_run.sh) (`STAGE=features | cv | inputs | maps`; its header
lists every run done).

### 11.1 Data

| Item | Value |
|---|---|
| Training | `ECE_hist`, 2008–2018 (HR v1, EC-Earth) |
| Futures | `ECE_ssp126`, `ECE_ssp585`; 2040–2050 and 2090–2100 |
| Source | `/CECI/proj/mastdata/Macrobenthos_BS/climate_projections_HR_daily_NWS/v1/` (`SOURCE_HR_RUNS`) |
| Copy used | `/gpfs/projects/acad/bsmfc/benthicAI/datasets/projections/climate_projections_HR_daily_NWS/v1/` (`FOLDER_HR_RUNS`), exact copy by [copy_hr_runs.sh](../cluster/jobs/copy_hr_runs.sh), because `/CECI` is not mounted on the compute nodes |
| Files | `data_daily_<period>.nc` (the inputs); `data_monthly_<period>.nc` and `decadal_stats/stats_month_<period>.nc` (checks only) |
| Grid | 215 × 245, 14,613 wet bottom cells |
| Known gap | The two SSP5-8.5 files lack 31 December of their last year (2050, 2100), in the source too. Accepted. |

Periods and paths are in `HR_PERIODS`, `FOLDER_HR_RUNS`, `FOLDER_RUN_FEATURES` of
[benthic/config/__init__.py](../benthic/config/__init__.py).

### 11.2 Features and their uncertainty

[build_run_features.py](../experiments/build_run_features.py) (job [run_features_job.sh](../cluster/jobs/run_features_job.sh),
about 1 min per period), for every wet cell and every year of the 11:
- `<var>_mean`, `<var>_std`, `<var>_min`: mean, std and minimum of the **daily** values over the year, for
  votemper, dox, poc, par, fCSED, sCSED, botfluxPOC, botstress (`RUN_VARIABLES` in
  [benthic/data/climate.py](../benthic/data/climate.py));
- `hypoxia_days`: days with bottom oxygen < 62.5 mmol m⁻³, and `hypoxia_days_log1p` = log(1 + days), taken per year.

Each feature is stored as **value = mean over the 11 years** and **`<feature>_sigma` = std over the years (ddof 1)**:
the year-to-year variability of the decadal value. Written to `FOLDER_RUN_FEATURES/<scenario>_<period>.nc`
(`/gpfs/scratch/acad/bsmfc/fadobbat/run_features/`).
- **Why this σ.** The alternative, the mean of the monthly (or daily) stds of the colleague's files, measures the
  variability *within* a year and overstates the year-to-year σ 1.1–2.6× (monthly) to 1.1–7.7× (daily).
- **Checks** (printed by the job): hypoxia days equal the sum of the colleague's `DOX_bottom_hypoxia_days` in 100%
  of (cell, year); means match `<var>_overall_mean` of `stats_month` to about 0.1–0.6% of the spread across cells.
- **Excluded:** salinity (decision: seen as problematic; `--salinity` builds a separate `_salinity.nc` for the
  test of 11.5 only) and sediment (ignored by every earlier model, Section 7.2).
- **Stations.** Each station takes the nearest wet cell of the run (`run_station_features`; median 0.97 km, max
  1.66 km): 193 stations in **145 cells**. Folds are grouped by cell (`input_groups` on the cell index), same seed
  and protocol as Section 4.

### 11.3 Input uncertainty in the GP (`--input_sigma`)

With `--train_run --input_sigma`, every input is a Gaussian, value x with std s, and the classifier uses the
**expected RBF kernel** (`UncertainInputRBFKernel` in [run_gp_classifier.py](../experiments/run_gp_classifier.py)):

```
k(i, j) = Π_d  l_d / sqrt(l_d² + s_id² + s_jd²) · exp( −½ Σ_d (x_id − x_jd)² / (l_d² + s_id² + s_jd²) ),   k(i, i) = 1
```

- It is the RBF kernel averaged over both inputs' distributions: a station with noisy inputs is "blurred", and
  carries less weight in the fit.
- The inputs are passed as [values, sigmas]; σ is divided by the same std as the values (`standardize_inputs`).
  Inducing points have σ = 0. Lengthscale prior median √(number of inputs).
- Checked: σ = 0 gives the plain RBF (to 4e-16); the kernel matches a Monte Carlo average of RBF values.
- In maps ([run_map_hr.py](../experiments/run_map_hr.py) `--input_sigma`) each cell carries the σ of its own period,
  so the futures' year-to-year variability enters the projected uncertainty.
- sklearn has no σ and stays the reference.

### 11.3b Model of the four indices (`--index_model`, 8 Dec)

de, mi, ir and dep are continuous indices on [0, 1], modelled until now as two-class compositions [v, 1 − v]
(Section 3.2). That assumes binomial noise v(1 − v)/N, which shrinks near 0 and 1, and the CV shows it: the
classifier's 90% intervals cover only 0.82–0.85 of the stations for de, mi and dep (sklearn 0.91), and sklearn
matches or beats it on these four indices in every experiment. Two alternatives, each one GP per index with the
same kernel and priors:
- `gaussian`: GP on logit(v), Gaussian noise learned (like log(total));
- `beta`: GP with a Beta likelihood, mean sigmoid(f), precision φ learned (`BetaNoiseLikelihood`).

For both, v is squeezed into (0, 1) as (v(n − 1) + ½)/n before fitting (Smithson & Verkuilen 2006), and mapped back
after. On synthetic data both run and stay in [0, 1]; the logit-Gaussian is sensitive to the stations at exactly 0
or 1 (they become large logits, which inflate its noise). CV runs: `gpc_hr_old8_sigma_beta`,
`gpc_hr_old8_sigma_gauss`, to compare with `gpc_hr_old8_sigma` (classifier). `run_map_hr.py` and the launcher take
the same option (`INDEX_MODEL=`).

Result (old8 with σ; R², coverage of the 90% interval; sklearn: R² 0.31–0.37, coverage 0.88–0.92):

| Index | classifier | Beta | logit-Gaussian |
|---|---|---|---|
| de | 0.273, 0.83 | 0.261, **0.93** | 0.271, 0.92 |
| mi | 0.313, 0.83 | 0.324, **0.94** | 0.333, 0.94 |
| ir | 0.311, 0.87 | 0.307, **0.91** | 0.316, 0.93 |
| dep | 0.343, 0.85 | 0.336, **0.94** | 0.356, 0.93 |

Both alternatives fix the over-confidence of the classifier (coverage 0.83–0.87 → 0.91–0.94); R² and CRPS move
by about ±0.02, within noise. The logit-Gaussian has slightly higher R² but wider intervals (width 3.1–3.4 data
std) and a worse CRPS on de and ir. **Beta is chosen**: calibrated, CRPS as the classifier, and the textbook model
of a variable on [0, 1].

### 11.4 Input selection

[select_run_features.py](../experiments/select_run_features.py): Spearman correlations at the 145 station cells,
checked over the 14,613 cells ≤ 200 m, then greedy pruning (`-t` threshold; a std or min goes before a mean).
Writes `run_features_correlation.csv` and `run_features_kept.csv` (the default `FEATURES` of the launcher).
- Strong pairs: sCSED–botfluxPOC −0.98, fCSED–sCSED 0.96, poc–botstress 0.89, dox–hypoxia days −0.86,
  votemper_min–poc −0.93; most std and min features duplicate their mean (0.89–0.99), except dox_std and
  botstress_min.
- σ relative to the spread across stations: PAR 0.02, botstress 0.09, sCSED 0.15, POC 0.18, POC flux 0.28,
  oxygen 0.34, temperature 0.35, hypoxia days 0.65, winter temperature minimum 0.83.
- **First choice, "new7"** (means only, |ρ| < 0.9, botfluxPOC_mean instead of sCSED_mean): votemper_mean,
  dox_mean, hypoxia_days_log1p, poc_mean, par_mean, botfluxPOC_mean, botstress_mean.
- **It turned out weaker than the earlier inputs** (11.5): the minima and dox_std carry skill that hypoxia days,
  POC and bottom stress don't replace.

### 11.5 Cross-validation (15 folds, same folds for all runs)

| Run (`<name>_*.csv`, `cluster/logs/<name>.log`) | Inputs | σ | Classifier R² | median | CRPS | sklearn R² |
|---|---|---|---|---|---|---|
| `gpc_hr_sigma` | new7 | yes | 0.261 | 0.243 | 0.457 | 0.273 |
| `gpc_hr_nosigma` | new7 | no | 0.265 | 0.238 | 0.452 | 0.273 |
| `gpc_hr_new7_sCSED` | new7 + sCSED_mean | no | 0.268 | 0.241 | 0.451 | 0.268 |
| `gpc_hr_old8` | votemper_mean, votemper_min, dox_mean, dox_min, dox_std, sCSED_mean, botfluxPOC_mean, par_mean | no | **0.285** | **0.276** | **0.444** | 0.293 |
| `gpc_hr_old8_sal` | old8 + vosaline_mean | no | 0.286 | 0.276 | 0.444 | 0.290 |
| `gpc_hr_old8_hyp` | old8 + hypoxia_days_log1p | no | 0.280 | 0.270 | 0.445 | 0.293 |
| `gpc_hr_old8_sigma` | old8 | yes | 0.263 | 0.240 | 0.456 | 0.292 |
| `gpc_hr_old8_hyp_sigma` | old8 + hypoxia_days_log1p | yes | 0.261 | 0.239 | 0.457 | 0.293 |
| `gpc_hr_old8_sigma_beta` | old8, Beta indices | yes | 0.263 | 0.246 | 0.456 | 0.292 |
| `gpc_hr_old8_sigma_gauss` | old8, logit-Gaussian indices | yes | 0.264 | 0.244 | 0.456 | 0.292 |
| `gpc_hr_final` | old8, Beta indices | no | to run | | | |
| for reference: `gpc_exp` (Section 7.1) | 11 hindcast inputs | no | 0.308 | 0.278 | 0.434 | 0.318 |

R² over the 55 outputs; "median" is the median per-output R². The trait table is in each log.
- **σ in training: rejected.** With new7 it cost nothing (0.261 vs 0.265), but with old8 it costs 0.02 in R² and
  0.036 in median R² and lowers 12 of 17 traits (sediment_mixing 0.32 → 0.22, posegrp 0.28 → 0.21), with no gain
  in coverage. The skill of old8 comes from the minima, which have the largest year-to-year σ (votemper_min:
  0.83 of its spread across stations): the expected kernel blurs exactly those inputs. Note that σ was the full
  year-to-year std, the most blurring choice; the uncertainty of an 11-year mean, σ/√11, was not tested in
  training. The input uncertainty is instead propagated at prediction time (11.6).
- **Hypoxia days: rejected.** No gain on old8, with or without σ (0.280 vs 0.285; 0.261 vs 0.263); dox_mean and
  dox_min already carry its information.
- **old8 beats new7 on 15 of 17 traits** (sediment_mixing 0.21 → 0.32, endo_bioconstruction +0.07, posegrp
  0.23 → 0.28). sCSED is not the reason (new7 + sCSED = new7); the minima and dox_std are.
- **Salinity adds nothing** (0.286 vs 0.285): excluding it costs no skill.
- **The remaining gap to `gpc_exp`** (0.285 vs 0.308) is the change of training data (free climate run instead of
  the hindcast; the earlier HR run with 11 inputs gave 0.284), not the input choice.

### 11.6 Maps with new7 (8 Dec; to be redone with the final inputs)

[run_map_hr.py](../experiments/run_map_hr.py), job [map_hr_job.sh](../cluster/jobs/map_hr_job.sh): fits on the 193
stations, predicts the 14,613 cells ≤ 200 m of the run, and for a future also the present on the same grid
(`change_*` sampled jointly). Maps `HR_ECE_hist_<TAG>.nc`, `HR_ECE_<ssp>_<period>_<TAG>.nc` in `FOLDER_MAPS`;
quick-looks moved to `maps/` in the repository; summaries `map_plots/hr_{sigma,nosigma}_summary.csv` and
`map_plots/projection_{heatmap,top_changes}_HR_{sigma,nosigma}.png`.

- SSP1-2.6 2040 ≈ no change; SSP1-2.6 2090 and SSP5-8.5 2040 small (abundance −5 to −13%).
- **SSP5-8.5 2090–2100:** abundance −24% (σ) / −32% (no σ); dep, de, ir, mi indices −14 to −28% (relative);
  internal offspring development, precocial (posegrp3) and deep burrowers (15–30 cm) −18 to −29%, confident
  decrease in 43–68% of cells; gains for slow mobility, homogamy, lecithotrophy, opportunists (+3 to +5 points).
- **Opportunists (posegrp2, 56% today):** +4 points only under SSP5-8.5 2090 (+2 in 2040), mainly at the expense of
  precocials (−4 points, −29%); none under SSP1-2.6. A mild shift toward today's shelf-edge community.
- **σ vs no σ:** same direction for 77–91% of modalities and the same ranking; no σ gives somewhat larger changes.
- **Extrapolation:** `nn_distance_ratio` about 1–2 in the present, **3–5 over the whole shelf in SSP5-8.5 2090**:
  the strongest signal is also the most extrapolated; trust its direction more than its size.

### 11.6b New map layers (8 Dec)

- **MESS** (`mess`, `mess_variable` in every map of `run_map_hr.py`): multivariate environmental similarity
  surface (Elith, Kearney & Phillips 2010), as in species distribution models. Per input, a similarity to the
  stations (largest at their median, negative outside their range); MESS is the minimum over the inputs, and
  `mess_variable` the index (in `features`) of the input reaching it (the "most dissimilar variable", MoD).
  **MESS < 0 = at least one input outside the range of the stations** (`n_outside_range > 0`). It checks the
  inputs one by one; `nn_distance_ratio` also catches new combinations of in-range inputs.
  `plot_paper_figures.py --hatch_mess` cross-hatches MESS < 0; `analyze_projections.py` reports the share of cells
  with MESS < 0 and the input most often responsible.
- **Schoener's D** (`schoener_d` column of the projection summary): overlap of the present and future maps of each
  output, both normalized to sum 1 over the cells, D = 1 − ½ Σ|pᵢ − qᵢ| (Schoener 1968; Warren et al. 2008). 1 =
  the same spatial pattern whatever the level; it shows whether a modality **moves in space**, while `change`
  shows whether it changes in level. For trait shares it is an overlap of spatial patterns, not a niche overlap.
- **Propagated input uncertainty** (`--propagate_sigma decadal`, launcher `PROPAGATE=decadal`): a second file
  `<map>_propagated_decadal.nc`, made with the same fitted model (no retraining): for each of `--input_draws` (50)
  draws, the inputs of every cell are drawn from N(x, (σ/√11)²), independently for present and future, σ the
  year-to-year std of the period. The question it answers: **would the change hold with another 11 years of the
  same climate?** Its intervals and `p_increase` include that natural decadal variability on top of the model
  uncertainty; comparing the two files separates the two sources. `yearly` (full σ) gives the spread over single
  years instead, which doesn't match a model trained on decadal means.

- **RMSE** next to R²: `python experiments/cv_scores.py <name>` recomputes, from `<name>_predictions.csv` (no
  rerun), the pooled R² (identical to the log) and the RMSE per trait and per output, in the unit of the trait
  (shares, scaled index, abundance), with the spread of the data for comparison. Written to `<name>_scores.csv`
  and `<name>_scores_outputs.csv`.
- **Uncertainty maps:** `plot_paper_figures.py --field uncertainty` (width of the 90% interval of the mapped
  values) or `--field change_uncertainty` (of the change), in the layout of Figs. 8–11 plus total abundance
  (relative width).

### 11.7 Status and next steps (8 Dec)

1. **Final model (decided 8 Dec): old8 inputs, no σ in training, Beta for the four indices**, other settings as
   Section 5.3. Confirmation CV: `STAGE=cv NAME=gpc_hr_final SIGMA=0 INDEX_MODEL=beta FEATURES="<old8>"`.
   (The `old8` map jobs were cancelled; only `HR_ECE_hist_old8_sigma.nc` was written.)
2. Maps: `STAGE=maps TAG=final SIGMA=0 INDEX_MODEL=beta PROPAGATE=decadal FEATURES="<old8>"`, then
   `analyze_projections.py` on `HR_ECE_ssp*_final.nc` and on `HR_ECE_ssp*_final_propagated_decadal.nc`, and
   `plot_projection_summary.py` (commands in the launcher's header).
4. Lengthscales of the final run: `python experiments/summarize_lengthscales.py <name>` (it reads the offline W&B
   runs too).
5. Redo the opportunist / hypoxia reading on those maps (new7 lacked dox_min).
