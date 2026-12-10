# Benthic trait model trained on the HR climate run

This document describes the model currently in use: its data, its configuration, how it is evaluated, what the
maps contain, and how to rerun everything. The history of the experiments behind these choices is in
[GP_CLASSIFIER.md](GP_CLASSIFIER.md) (lab notebook); this file only states what is used and why, in one line.

State on 8 December 2026.

**Contents**

1. [Purpose](#1-purpose)
2. [Data](#2-data)
3. [Model](#3-model)
4. [Evaluation](#4-evaluation)
5. [Maps and projections](#5-maps-and-projections)
6. [How to run](#6-how-to-run)
7. [Limits](#7-limits)
8. [Files](#8-files)

---

## 1. Purpose

Map the functional traits of the macrobenthos of the NW Black Sea shelf today, and project them to 2040–2050 and
2090–2100 under SSP1-2.6 and SSP5-8.5.

The model learns, from 193 sampled stations, how the trait composition of a community depends on the bottom
environment. It is trained on the **present of a high-resolution (HR) climate run** and applied to the **futures of
the same run**. Present and future therefore share the run's biases, and the projected change is the change within
one consistent model world. No other environmental data is used (no reanalysis, no other climate run).

---

## 2. Data

### 2.1 Stations and traits (outputs)

- **193 stations** of the NW shelf (2008–2017), 8–147 m deep, 42.0–46.5°N, 27.5–31.5°E
  (`training_validation.zarr` for the traits, `station_coordinates.pt` for the positions; paths in
  [benthic/config/__init__.py](../benthic/config/__init__.py)).
- **55 outputs in 17 traits** ([benthic/data/const.py](../benthic/data/const.py)):

| Kind | Traits | Values |
|---|---|---|
| Proportion traits (8) | body_mass, life_span, sexuality, offspring_development, mobility, feeding_type, substratum_depth_occupancy, posegrp (1 = episodic, 2 = opportunist, 3 = precocial) | shares of the modalities, summing to 1 |
| Effect traits (4) | endo_bioconstruction_type, endo_bioconstruction_depth, sediment_mixing_type, ventilation_pumping | counts per modality, summing to the station total; modelled as shares plus the total |
| Indices (4) | de (biodeposition), mi (biomixing), ir (bio-irrigation), dep (deposit feeding) | continuous, min–max scaled to [0, 1] over the stations |
| Total abundance | sum of an effect trait's counts (the same for the 4 effect traits) | 2–136; its exact unit is to be confirmed with the data providers (Section 7) |

### 2.2 Climate run

| Item | Value |
|---|---|
| Run | HR v1, EC-Earth forcing, NW shelf, 215 × 245 grid, 14,613 wet bottom cells |
| Training period | `ECE_hist`, 2008–2018 |
| Projections | `ECE_ssp126` and `ECE_ssp585`, 2040–2050 and 2090–2100 |
| Source | `/CECI/proj/mastdata/Macrobenthos_BS/climate_projections_HR_daily_NWS/v1/` |
| Copy used | `/gpfs/projects/acad/bsmfc/benthicAI/datasets/projections/climate_projections_HR_daily_NWS/v1/` (`FOLDER_HR_RUNS`; `/CECI` is not mounted on the compute nodes) |
| File used | `data_daily_<period>.nc`: daily bottom fields |
| Gap | the SSP5-8.5 files lack 31 December of their last year (also in the source); accepted |

### 2.3 Inputs (features)

For every wet cell and every year of the period, a yearly statistic of the **daily** bottom values is computed;
the input is its **mean over the 11 years** ([build_run_features.py](../experiments/build_run_features.py)).

| Input | Definition |
|---|---|
| `votemper_mean` | mean bottom temperature |
| `votemper_min` | minimum (winter) bottom temperature |
| `dox_mean` | mean bottom oxygen |
| `dox_min` | minimum bottom oxygen |
| `dox_std` | within-year standard deviation of bottom oxygen |
| `sCSED_mean` | mean of the model's `sCSED` sediment variable |
| `botfluxPOC_mean` | mean bottom flux of particulate organic carbon (negative by the run's sign convention; the same convention in training and projection) |
| `par_mean` | mean light at the bottom |

Each input also has `<input>_sigma`, the standard deviation over the 11 years (ddof 1): its year-to-year
variability. It is not a model input; it is used to propagate the climate's natural variability into the maps
(Section 5.2).

**Why these 8.** They give the best cross-validated skill among the sets tested. The minima (winter temperature,
oxygen minimum) and the oxygen variability carry skill that means alone don't.
Not used:
- salinity (excluded by decision; adds no skill),
- sediment type (gravel, mud/sand; never used by the models),
- hypoxia days (no skill beyond `dox_mean` and `dox_min`),
- POC concentration and bottom stress (weaker than the set above).

**Stations ↔ run.** Each station takes the inputs of its nearest wet cell of the run (median 0.97 km, max 1.66 km):
193 stations in **145 cells**. The run is a free climate simulation, so its years can't be matched with the
sampling years: every station gets the 2008–2018 climate of its cell.

---

## 3. Model

Code: [experiments/run_gp_classifier.py](../experiments/run_gp_classifier.py) (`fit_classifier`,
`predict_classifier`).

**Structure: one model per trait, 17 models for the 55 outputs.**
- **Between traits: independent.** Each trait is fitted on its own; nothing is shared between traits.
- **Within a trait: one joint model.** A trait with K modalities has K latent GP functions, fitted together. They
  are coupled by the softmax likelihood (the shares sum to 1, so a station's observed composition informs all K
  functions) and by shared lengthscales (all respond to the same inputs at the same scale). Each latent has its own
  amplitude and mean.
- **Single-output traits** (the 4 indices, abundance): one GP each.
- **Every function uses all 8 inputs at once.** The kernel has one lengthscale per input (ARD): a short lengthscale
  means the trait responds strongly to that input, a very long one that the input is effectively ignored.

Example: posegrp is one model with 3 latent functions (episodic, opportunist, precocial) of the 8 inputs, sharing 8
lengthscales. In total: 12 classifiers (proportion and effect traits, 3 to 5 latents each, 51 latents) and 5 single GPs.

### 3.1 Proportion and effect traits: GP classifier

```
f_1(x), …, f_K(x)  ~  independent GPs over the 8 inputs (one per modality)
q(x) = softmax(f(x))                                   expected composition
log p(p | f) = N · Σ_k p_k log q_k  (+ const)          soft-label multinomial, p = observed shares
```

- A composition is a "soft classification" of the community: the softmax keeps shares positive and summing to 1,
  and a modality at 0% simply contributes nothing (no zero replacement).
- **Dispersion N**, per trait, is estimated from the stations sharing a cell:
  Σ_k Var_within(p_k) = Σ_k q_k(1 − q_k)/N (capped at 1000). It sets how noisy a single station is.
- Effect traits are modelled as shares (count / station total); the total is modelled on its own (3.3).

### 3.2 Indices (de, mi, ir, dep): GP with a Beta likelihood

```
f(x) ~ GP,     μ(x) = sigmoid(f(x)),     v ~ Beta(μ φ, (1 − μ) φ)
```

- One GP per index; φ (precision) is learned. The variance μ(1 − μ)/(1 + φ) is learned from all stations, so the
  intervals are calibrated (the two-class classifier used before gave intervals covering only 83–87% of stations
  instead of 90%).
- Values of exactly 0 or 1 are moved into (0, 1) before fitting, v' = (v(n − 1) + ½)/n, and moved back after
  (shift at most 0.003).

### 3.3 Total abundance: GP regression

One GP on standardized log(total), Gaussian likelihood.

### 3.4 Kernel, priors and inference (all models)

| Setting | Value | Flag |
|---|---|---|
| Kernel | RBF with one lengthscale per input (ARD), times an amplitude | `--kernel rbf` |
| Lengthscales | shared by the modalities of a trait (8 per trait instead of 8 × K) | `--share_kernel trait` |
| Lengthscale prior | log-normal, median √8 ≈ 2.8 on standardized inputs, log-sd 0.5 | `--priors` |
| Amplitude prior | exponential, mean 1 (lets a trait without signal become flat) | `--outputscale_prior_type exponential` |
| Mean | one constant per latent | |
| Inputs | standardized with the training stations' mean and std | |
| Inference | variational; inducing points = all distinct training inputs, fixed (no sparse approximation) | |
| Optimizer | Adam, learning rate 0.05, 500 steps; expected log-likelihood by Monte Carlo (16 samples) | |
| Index model | Beta likelihood | `--index_model beta` |
| Input uncertainty in training | not used | (no `--input_sigma`) |

Hyperparameters are MAP estimates: short lengthscales (wiggly functions) need support from the data.

### 3.5 Predictions

Predictions are samples (1000 in cross-validation, 500 in maps):
- **for a station** (evaluation): samples of the latent GPs, then of the data noise (multinomial with N trials,
  Beta, or Gaussian for log-abundance). These intervals are for an observed station;
- **for a map cell**: samples of the expected values only (softmax(f), sigmoid(f), exp(f)), i.e. the uncertainty
  of the model, without the scatter between stations.

### 3.6 Reference model

A scikit-learn GP (constant × RBF-ARD + white noise) on all 55 standardized outputs with one shared kernel,
evaluated on the same folds. It ignores the structure of the traits (it can give negative shares or shares not
summing to 1).

---

## 4. Evaluation

### 4.1 Protocol

- **Grouped cross-validation:** stations of the same run cell are never split between training and validation
  (145 groups). 10 outer folds; test fold 0 is held out; on the rest, 3 repetitions × 5 folds = **15 validation
  folds**, seed 1. Validation folds of a repetition are pooled (each station predicted once), then averaged over the
  3 repetitions.
- **Metrics:**
  - **R² per trait:** 1 − SS_res/SS_tot summed over the stations and the modalities of the trait (a Brier skill
    score for compositions). Effect traits are scored as shares, abundance on its own scale. Main metric.
  - **RMSE per trait,** in the trait's unit (share, index, abundance), next to the spread of the data
    ([cv_scores.py](../experiments/cv_scores.py)).
  - **Coverage** of the 90% predictive interval (target 0.90), and its width relative to the data's standard
    deviation (3.29 = no knowledge).
  - **CRPS** (normalized), a proper score of the whole predictive distribution; lower is better.
  - Training R² next to validation R²: how much is learned by heart.
- **Noise ceiling** (`ceiling.csv_traits.csv`): the best R² reachable given the scatter between stations of the same
  place, 0.44–0.71 per trait. It's optimistic (replicates share campaign and lab).

### 4.2 Skill

Final run: `gpc_hr_final` (8 Dec; log `cluster/logs/gpc_hr_final.log`, scores `gpc_hr_final_scores.csv` and
`gpc_hr_final_scores_outputs.csv` from `python experiments/cv_scores.py gpc_hr_final`).

**Overall** (55 outputs): R² 0.285 (sklearn 0.292), median per output 0.278 (0.302); coverage of the 90% interval
**0.900**; CRPS 0.444 (0.449); training R² median 0.50 (0.60), so the model learns less by heart than the reference.

**Scales.** Every RMSE is in the unit of its trait, and is best read against the spread of the data (sd column):
- **Shares** (proportion traits, effect traits as shares): fractions 0–1, so an RMSE of 0.079 = 7.9 percentage
  points. The RMSE is pooled over the modalities of the trait (all modalities of all stations).
- **Indices** (de, mi, ir, dep): min–max scaled to 0–1 over the stations; station means 0.35–0.44, sd 0.16–0.20.
  An RMSE of 0.13 = 13% of the observed range.
- **Total abundance**: the unit of the trait tables (to be confirmed, Section 7). Over the 173 evaluated stations:
  mean 62, median 59, sd 25, interquartile range 45–79, range 2–136. **RMSE 21** (sd 25); mean absolute error 17;
  median absolute error 14, i.e. **24% of the observed value** at a typical station.
- **RMSE / sd** is the share of the spread left unexplained (√(1 − R²) if the errors were unbiased): 0.65 for
  sexuality, 0.83 for abundance, 0.93 for substratum depth.

**Per trait** (R², mean over 3 repetitions; RMSE in the unit of the trait, next to the spread of the data):

| Trait | Ceiling | R² | sklearn R² | RMSE | Data sd | Coverage 90 |
|---|---|---|---|---|---|---|
| sexuality | 0.71 | **0.57** | 0.52 | 0.079 | 0.121 | 0.94 |
| mobility | 0.68 | **0.51** | 0.49 | 0.069 | 0.098 | 0.90 |
| offspring_development | 0.66 | **0.44** | 0.40 | 0.076 | 0.101 | 0.86 |
| life_span | 0.52 | **0.37** | 0.34 | 0.069 | 0.087 | 0.93 |
| dep | 0.56 | 0.33 | **0.37** | 0.128 | 0.157 | 0.94 |
| sediment_mixing_type | 0.62 | **0.32** | (−0.7) | 0.073 | 0.088 | 0.91 |
| total_abundance | 0.61 | 0.31 | **0.36** | 21 | 25 | – |
| mi | 0.60 | 0.31 | 0.32 | 0.146 | 0.176 | 0.93 |
| body_mass | 0.56 | **0.31** | 0.30 | 0.083 | 0.100 | 0.90 |
| ir | 0.60 | 0.30 | 0.31 | 0.133 | 0.159 | 0.90 |
| posegrp | 0.56 | **0.29** | 0.28 | 0.096 | 0.114 | 0.85 |
| de | 0.57 | 0.27 | **0.33** | 0.168 | 0.196 | 0.91 |
| ventilation_pumping | 0.48 | **0.23** | (−1.6) | 0.107 | 0.122 | 0.88 |
| endo_bioconstruction_depth | 0.48 | **0.22** | (−0.5) | 0.068 | 0.077 | 0.91 |
| endo_bioconstruction_type | 0.48 | **0.19** | (−1.4) | 0.094 | 0.105 | 0.89 |
| feeding_type | 0.54 | 0.16 | 0.15 | 0.084 | 0.092 | 0.90 |
| substratum_depth_occupancy | 0.44 | 0.16 | **0.20** | 0.063 | 0.068 | 0.92 |

Bold: the better of the two models when the difference is at least 0.02. Values in brackets: sklearn's effect
traits converted to shares, not valid compositions (Section 3.6).

- **On average 54% of the noise ceiling.** Best: sexuality, mobility, offspring development (66–80% of their
  ceiling); weakest: feeding type and substratum depth (R² 0.16, 30–37%).
- **The classifier wins on 11 of 17 traits**, and is the only valid model for the 4 effect traits. sklearn is better
  on abundance (0.36 vs 0.31), on de and dep (by 0.04–0.06) and on substratum depth.
- **Calibration:** 90% intervals cover 0.85–0.94 of the stations per trait (0.90 overall). The indices, with the
  Beta likelihood, cover 0.90–0.94 (0.83–0.87 with the earlier two-class model). Slightly over-confident:
  posegrp (0.85) and offspring development (0.86).
- **RMSE vs spread:** errors are 65–93% of the spread of the data (sexuality 0.079 vs 0.121; abundance 21 vs 25).
  Most of the variation between single stations stays unexplained, as the noise ceiling already says: replicate
  stations differ a lot from each other.

---

## 5. Maps and projections

Code: [experiments/run_map_hr.py](../experiments/run_map_hr.py), one job per period
([map_hr_job.sh](../cluster/jobs/map_hr_job.sh)). Each job fits the model once on all 193 stations (about 3 min),
then predicts the 14,613 cells ≤ 200 m. For a future period, the present is predicted jointly on the same cells, so
the change and its interval are consistent.

Maps: `HR_ECE_hist_final.nc` (present) and `HR_ECE_<ssp>_<period>_final.nc`, each with its
`_propagated_decadal.nc` version and quick-look PNGs, in **`final_maps/`** in the repository (moved there from
`FOLDER_MAPS` = `/gpfs/scratch/acad/bsmfc/fadobbat/maps/`, where map jobs write; scratch is not backed up).

### 5.1 Content of a map (dims `y, x`, coordinates `lat, lon`)

| Variable | Meaning |
|---|---|
| `<output>`, `<output>_q05`, `<output>_q95` | mean and 90% interval of every output (the future for a projection) |
| `<effect modality>_share`, `total_abundance` (+ q05, q95) | effect traits as shares, and abundance |
| `present_*` | the same for the present, on the same cells (projections) |
| `change_*`, `change_*_q05`, `change_*_q95` | future − present, with its 90% interval |
| `change_*_p_increase` | probability that the change is positive; **confident** if > 0.9 or < 0.1 |
| `n_outside_range` | number of inputs outside the range of the stations |
| `mess`, `mess_variable` | MESS (multivariate environmental similarity surface, Elith et al. 2010): the lowest similarity of the cell's inputs to the stations; **negative = at least one input outside the stations' range**; `mess_variable` = the input responsible (index in `features`) |
| `nn_distance_ratio` | distance to the nearest station in standardized input space, divided by the typical distance between stations: ≈ 1 interpolation, 2–3 somewhat outside, > 3 extrapolation (also catches new combinations of in-range inputs, which MESS doesn't) |
| `input_<feature>`, `input_<feature>_sigma` | the inputs and their year-to-year σ |

### 5.2 Two versions of each map

| File | Uncertainty included |
|---|---|
| `<map>.nc` | the model's: limited data, distance to the stations |
| `<map>_propagated_decadal.nc` | the model's **plus natural decadal variability**: the same fitted model, with the inputs of every cell drawn 50 times from N(x, (σ/√11)²), independently for present and future |

The second version answers: **would the projected change still hold with another 11 years of the same climate?**
Comparing the two separates the two sources of uncertainty. Nothing is retrained.

### 5.3 Analysis and figures

| Step | Command (from the repository root) | Output |
|---|---|---|
| Summary of the changes | `python experiments/analyze_projections.py --maps $MAPS/HR_ECE_ssp*_final.nc -o map_plots/hr_final_summary.csv` | per map and output: present mean, mean change, relative change, share of cells with a confident increase / decrease, **Schoener's D**; per map: share of cells with MESS < 0 and its main input, median `nn_distance_ratio` |
| Heatmap of all changes | `python experiments/plot_projection_summary.py --summary map_plots/hr_final_summary.csv --resolution HR_trainrun --suffix final` | `map_plots/projection_heatmap_HR_final.png` (every modality × scenario × decade; dot = confident in > 50% of cells), `projection_top_changes_HR_final.png` |
| Quick-looks of existing maps | `python experiments/plot_quicklooks.py final_maps/*.nc [--plot total_abundance mess …]` | `<map>_<variable>.png` next to each map, with the stations |
| Maps, paper layout | `python experiments/plot_paper_figures.py --map <map>.nc --field future\|change\|uncertainty\|change_uncertainty [--hatch] [--hatch_mess] --out map_plots/final` | posegrp, offspring development, substratum depth, indices (+ abundance for uncertainty). `--hatch`: change not confident; `--hatch_mess`: MESS < 0 |

All map figures mark the sampled stations as white dots (`--no_stations` to hide them in the paper layout).
`$MAPS` = `final_maps` (new maps are written to `/gpfs/scratch/acad/bsmfc/fadobbat/maps` first). For the version with natural variability, use
`HR_ECE_ssp*_final_propagated_decadal.nc` and `--suffix final_propagated_decadal`.

**Schoener's D** (Schoener 1968; Warren et al. 2008): overlap of the present and future maps of an output, both
normalized to sum 1 over the cells, D = 1 − ½ Σ|pᵢ − qᵢ|. 1 = the same spatial pattern whatever the level. It shows
whether a modality **moves in space**; the mean change shows whether it changes **in level**.

### 5.4 Projection results (final model, 8 Dec)

Sources: `map_plots/hr_final_summary.csv` (and `hr_final_propagated_summary.csv`), figures
`map_plots/projection_heatmap_HR_final.png`, `projection_top_changes_HR_final.png` (and `_final_propagated_decadal`),
maps in the paper layout in `map_plots/final/`. Changes are means over the 14,613 cells; "confident" = share of
cells with `p_increase` > 0.9 (increase) or < 0.1 (decrease).

**Present map** (`HR_ECE_hist_final.nc`): plausible patterns (opportunists dominant at the hypoxic shelf edge,
precocials along the western coast, episodic species in the south and on the mid-shelf). MESS < 0 in 12% of the
cells (mostly the Dnieper–Bug area in the NE and the edges of the grid), median `nn_distance_ratio` 1.2.

**Extrapolation first.** In the futures, MESS < 0 (an input outside the stations' range) in 17% of the cells for SSP1-2.6 2040–2050,
29% for 2090–2100, 24% for SSP5-8.5 2040–2050 and **83% for SSP5-8.5 2090–2100**; the input responsible is almost
always the **winter minimum temperature** (56–80% of those cells). Median `nn_distance_ratio`: 1.5, 2.3, 2.3 and
**5.1**. By the end of the century under SSP5-8.5 the model extrapolates over most of the shelf: the direction of the
changes is more reliable than their size.

**Overview** (change since today, percentage points of share; abundance in %):

| | SSP1-2.6 2040–50 | SSP1-2.6 2090–2100 | SSP5-8.5 2040–50 | SSP5-8.5 2090–2100 |
|---|---|---|---|---|
| Total abundance | +3% | −9% | −12% | **−30%** |
| Opportunists (posegrp2, 57% today) | −0.5 | +5.6 | +5.5 | **+10** |
| Precocial (posegrp3, 14%) | +0.2 | −3.4 | −3.1 | **−5.6** |
| Episodic (posegrp1) | +0.3 | −2.3 | −2.4 | −4.6 |
| Homogamy | −0.4 | +2.4 | +2.1 | +8.6 |
| Lecithotrophic development | 0 | +3.5 | +3.4 | +9.2 |
| Deposit feeding (dep, 0.39 today) | ≈ 0 | −4 | −5 | **−9** |
| de, mi, ir | ≈ 0 | −1 to −3 | −3 | −5 to −7 |

- **SSP1-2.6 2040–2050: no change.** The few confident cells (12% on average) disappear once natural decadal
  variability is included (2%).
- **SSP1-2.6 2090–2100 ≈ SSP5-8.5 2040–2050:** a moderate, consistent shift; opportunists increase confidently in
  45% of the cells.
- **SSP5-8.5 2090–2100: the strongest shift.** Fewer animals (−30%; confident decrease in 20% of the cells), a
  weaker deposit-feeding and bioturbation potential (dep −24%, de, mi, ir down), and a community moving toward
  **opportunists, homogamy, lecithotrophic development and medium life spans** (3–10 y +7 points, the shorter and
  longer classes down), at the expense of precocial and episodic species, internal and planktotrophic development,
  the 0.001–0.01 body-mass class (−7, toward 0.01–1) and limited mobility (→ slow). This is the profile of today's hypoxic shelf-edge
  community. Confident in 43–49% of the cells for the leading modalities (dep, opportunists, precocials, homogamy).
- **Robust to natural decadal variability:** with the propagated σ/√11, the share of confident cells drops only
  from 23% to 17% (2090–2100 SSP1-2.6, 2040–2050 SSP5-8.5) and from 21% to 18% (SSP5-8.5 2090–2100), and the mean
  changes are unchanged (±0.002). Only SSP1-2.6 2040–2050 is within natural variability.
- **Figures** in `map_plots/final/`: `present_final_fig*` (present, MESS cross-hatched), `present_final_uncertainty_*`,
  and for SSP5-8.5 2090–2100 `*_future_*`, `*_change_*` (hatched = not confident, cross-hatched = MESS < 0),
  `*_uncertainty_*`, `*_change_uncertainty_*`, `*_propagated_decadal_change_*`. On the SSP5-8.5 2090–2100 change maps
  most of the shelf is cross-hatched: read them for the pattern, not the size.
- **Spatial patterns mostly keep their shape** (Schoener's D median 0.92–0.98): changes are mainly in level. The
  ones that also **move in space** (D 0.70–0.79, SSP5-8.5 2090–2100) are mixed lecithotrophic and internal
  development, precocials, homogamy and protandry.

---

## 6. How to run

**Rule: nothing long or multi-core on the login node.** Everything goes through Slurm (account `bsmfc`); the
launcher is [cluster/jobs/launch_hr_run.sh](../cluster/jobs/launch_hr_run.sh) (its header has every option). Python:
`source ~/miniconda3/etc/profile.d/conda.sh && conda activate benthic`.

```
OLD8="votemper_mean votemper_min dox_mean dox_min dox_std sCSED_mean botfluxPOC_mean par_mean"

# 0. Once: copy the HR run from /CECI (login node)
bash cluster/jobs/copy_hr_runs.sh

# 1. Features and their sigma, 5 periods (debug, a few minutes)
STAGE=features bash cluster/jobs/launch_hr_run.sh

# 2. Cross-validation of the model (debug, about 40 min)
STAGE=cv NAME=gpc_hr_final SIGMA=0 INDEX_MODEL=beta FEATURES="$OLD8" bash cluster/jobs/launch_hr_run.sh
python experiments/cv_scores.py gpc_hr_final

# 3. Maps: present and 4 futures, with the propagated version (debug, about 20 min each)
STAGE=maps TAG=final SIGMA=0 INDEX_MODEL=beta PROPAGATE=decadal FEATURES="$OLD8" bash cluster/jobs/launch_hr_run.sh

# 4. Analysis and figures (login node, light): commands of Section 5.3
```

The launcher refuses to overwrite: a CV run whose `<NAME>_traits.csv` exists, or maps whose
`HR_ECE_hist_<TAG>.nc` exists, must get a new name.

---

## 7. Limits

- **Space for time.** The model learns from differences between places today and applies them to changes in time.
  It shows associations, not causes.
- **Free climate run.** The run's 2008–2018 is a plausible climate, not the weather of the sampling years; each
  station is matched with its cell's decadal climate. The run's biases are shared by training and projections, but
  the model is only as realistic as the run.
- **Extrapolation.** By 2090–2100 under SSP5-8.5 the inputs of much of the shelf lie outside, or far from, what the
  stations cover (MESS < 0, `nn_distance_ratio` 3–5 with the earlier input set). There the GP falls back toward the
  mean: the direction of a change is more reliable than its size. Check `mess` and `nn_distance_ratio` before
  reading a map.
- **Skill.** On average the model reaches 54% of the noise ceiling (the best R² reachable from the stations);
  feeding type and substratum depth are weakly predicted (R² 0.16).
- **Indices** are scaled to the range of the stations, so predictions can't go beyond the observed extremes.
- **Abundance unit to confirm.** If the trait tables were built from log10(density + 1), "total abundance" is a sum
  of log-densities, not individuals per m², and a −30% change must be described accordingly.
- **Natural variability** is only included in the `_propagated_decadal` maps, and only through the inputs.

---

## 8. Files

**Code**

| File | Role |
|---|---|
| [benthic/config/__init__.py](../benthic/config/__init__.py) | paths (`FOLDER_HR_RUNS`, `HR_PERIODS`, `FOLDER_RUN_FEATURES`, `FOLDER_MAPS`) |
| [benthic/data/const.py](../benthic/data/const.py) | outputs and their groups |
| [benthic/data/climate.py](../benthic/data/climate.py) | run variables, `read_run_features`, `run_station_features` |
| [experiments/build_run_features.py](../experiments/build_run_features.py) | decadal inputs and σ from the daily run |
| [experiments/run_gp_classifier.py](../experiments/run_gp_classifier.py) | the model and its cross-validation |
| [experiments/cv_scores.py](../experiments/cv_scores.py) | R² and RMSE per trait and output |
| [experiments/run_map_hr.py](../experiments/run_map_hr.py) | maps (present, futures, propagated version, MESS) |
| [experiments/analyze_projections.py](../experiments/analyze_projections.py) | summary of the changes, Schoener's D, MESS statistics |
| [experiments/plot_projection_summary.py](../experiments/plot_projection_summary.py) | heatmap and top changes |
| [experiments/plot_quicklooks.py](../experiments/plot_quicklooks.py) | quick-look PNGs of existing maps, with the stations |
| [experiments/plot_paper_figures.py](../experiments/plot_paper_figures.py) | maps in the layout of Chevalier et al. (2025), values, changes, uncertainty |
| [experiments/select_run_features.py](../experiments/select_run_features.py) | correlations between candidate inputs |
| [cluster/jobs/launch_hr_run.sh](../cluster/jobs/launch_hr_run.sh) | launcher (features, CV, maps) |

**Results**

| Path | Content |
|---|---|
| `/gpfs/scratch/acad/bsmfc/fadobbat/run_features/*.nc` | decadal inputs and σ of the 5 periods |
| `gpc_hr_final_*.csv` (repository root) | cross-validation: per output, per trait, per station (`_predictions.csv`), scores (`_scores.csv`) |
| `final_maps/HR_ECE_*_final*.nc`, `final_maps/*.png` | final maps (1.4 GB) and their quick-looks |
| `map_plots/` | summaries and figures |
| `maps/` | quick-look PNGs of the maps |
