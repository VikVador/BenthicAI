> **Note (December 2026).** This document describes the development of the model and the earlier pipeline (`launch.sh`,
> `run_gp_classifier.py`, `run_map.py`, ...), whose scripts were removed. The current pipeline is described in the
> [README](../README.md); the model itself (`benthic/models/gp.py`) and its inputs are unchanged.

# Benthic trait model trained on the HR climate run

This document describes the model of the paper: its data, its configuration, how it is evaluated, what the
maps contain, and how to rerun everything. Section 9 gives the experiments behind every choice; the full lab
notebook (including the earlier model trained on the hindcast) is in the git history (`docs/GP_CLASSIFIER.md`,
commit "Snapshot of the GP classifier lab notebook").

State on 10 December 2026.

**Contents**

1. [Purpose](#1-purpose)
2. [Data](#2-data)
3. [Model](#3-model)
4. [Evaluation](#4-evaluation)
5. [Maps and projections](#5-maps-and-projections)
6. [How to run](#6-how-to-run)
7. [Limits](#7-limits)
8. [Files](#8-files)
9. [Why these choices](#9-why-these-choices)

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
| Source | `/CECI/proj/uliege/mastdata/Macrobenthos_BS/climate_projections_HR_daily_NWS/v1/` |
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

Code: [benthic/model.py](../benthic/model.py) (`fit_classifier`, `predict_classifier`; the settings in `CONFIG`).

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

| Setting | Value |
|---|---|
| Kernel | RBF with one lengthscale per input (ARD), times an amplitude |
| Lengthscales | shared by the modalities of a trait (8 per trait instead of 8 × K) |
| Lengthscale prior | log-normal, median √8 ≈ 2.8 on standardized inputs, log-sd 0.5 |
| Amplitude prior | exponential, mean 1 (lets a trait without signal become flat) |
| Mean | one constant per latent |
| Inputs | standardized with the training stations' mean and std |
| Inference | variational; inducing points = all distinct training inputs, fixed (no sparse approximation) |
| Optimizer | Adam, learning rate 0.05, 500 steps; expected log-likelihood by Monte Carlo (16 samples) |
| Index model | Beta likelihood |
| Input uncertainty in training | not used (propagated at prediction time, Section 5.2) |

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

- **Grouped cross-validation over all 193 stations:** stations of the same run cell are never split between
  training and validation (145 groups); 3 repetitions × 5 folds = **15 folds**, seed 1. Validation folds of a
  repetition are pooled (each station predicted once), then averaged over the 3 repetitions. There is no held-out
  test fold: a single fold of about 20 stations is not a representative test (per-fold median R² ranged from −0.10
  to 0.58 in a 10-fold check), so the skill is the cross-validation skill.
- **Metrics:**
  - **R² per trait (main metric):** for every modality, R² = 1 − SS_res/SS_tot between the observed and the
    predicted values over the stations; the R² of a trait is the plain mean over its modalities. Effect traits are
    scored as shares, abundance on its linear scale. The pooled R² (SS_res and SS_tot summed over the stations and
    the modalities, where modalities weigh by their variance; a Brier skill score for compositions) is kept as a
    secondary column (`r2_pooled`).
  - **RMSE per trait,** in the trait's unit (share, index, abundance), next to the spread of the data
    ([cv_scores.py](../experiments/cv_scores.py)).
  - **Coverage** of the 90% predictive interval (target 0.90), and its width relative to the data's standard
    deviation (3.29 = no knowledge).
  - **CRPS** (normalized), a proper score of the whole predictive distribution; lower is better.
  - Training R² next to validation R²: how much is learned by heart.
- **Noise ceiling** ([run_ceiling.py](../experiments/run_ceiling.py), `ceiling_traits.csv`): the best R² reachable
  given the scatter between stations of the same run cell (29 cells with several stations, 77 stations),
  0.44–0.71 per trait. It's optimistic (replicates share campaign and lab).
- **Shuffle test** (`STAGE=shuffle`): the outputs shuffled across stations; R² should drop to about 0, and the
  training R² says how much noise the model can fit (Section 9). On the 173-station CV: training R² median 0.019
  (sklearn 0.003), validation −0.045 (sklearn −0.018), intervals widened to 3.75 data std with coverage 0.93.

### 4.2 Skill

Final run: `gpc_hr_cv` (10 Dec, all 193 stations; log `cluster/logs/gpc_hr_cv.log`, scores `gpc_hr_cv_scores.csv`
and `gpc_hr_cv_scores_outputs.csv` from `python experiments/cv_scores.py gpc_hr_cv`).

**Overall** (55 outputs): R² 0.283 (sklearn 0.276), median per output 0.257 (0.272); coverage of the 90% interval
**0.900**; CRPS 0.445 (0.456); training R² median 0.48 (0.58), so the model learns less by heart than the reference.

**Scales.** Every RMSE is in the unit of its trait, and is best read against the spread of the data (sd column):
- **Shares** (proportion traits, effect traits as shares): fractions 0–1, so an RMSE of 0.071 = 7.1 percentage
  points. The RMSE is pooled over the modalities of the trait (all modalities of all stations).
- **Indices** (de, mi, ir, dep): min–max scaled to 0–1 over the stations; sd 0.16–0.20. An RMSE of 0.14 = 14% of
  the observed range.
- **Total abundance**: the unit of the trait tables (to be confirmed, Section 7). Over the 193 stations: mean 64,
  median 60, sd 25, interquartile range 48–80, range 2–136. **RMSE 22** (sd 25); mean absolute error 17; median
  absolute error 15, i.e. **25% of the observed value** at a typical station.
- **RMSE / sd** is the share of the spread left unexplained (√(1 − R²) if the errors were unbiased): 0.62 for
  sexuality, 0.87 for abundance, 0.91 for substratum depth.

**Per trait** (R², mean over 3 repetitions; RMSE in the unit of the trait, next to the spread of the data):

| Trait | Ceiling | R² | sklearn R² | RMSE | Data sd | Coverage 90 |
|---|---|---|---|---|---|---|
| sexuality | 0.71 | **0.62** | 0.57 | 0.071 | 0.115 | 0.94 |
| mobility | 0.68 | **0.49** | 0.46 | 0.068 | 0.094 | 0.89 |
| offspring_development | 0.66 | **0.45** | 0.40 | 0.073 | 0.098 | 0.86 |
| life_span | 0.52 | **0.39** | 0.35 | 0.067 | 0.085 | 0.91 |
| ir | 0.60 | 0.35 | 0.35 | 0.141 | 0.174 | 0.92 |
| body_mass | 0.56 | **0.33** | 0.30 | 0.079 | 0.097 | 0.89 |
| sediment_mixing_type | 0.62 | **0.33** | (−1.2) | 0.071 | 0.086 | 0.90 |
| dep | 0.56 | 0.32 | 0.31 | 0.135 | 0.164 | 0.94 |
| mi | 0.60 | 0.31 | **0.33** | 0.152 | 0.184 | 0.93 |
| posegrp | 0.56 | **0.31** | 0.28 | 0.093 | 0.112 | 0.86 |
| total_abundance | 0.61 | 0.25 | **0.28** | 22 | 25 | – |
| de | 0.56 | **0.24** | 0.22 | 0.173 | 0.199 | 0.91 |
| ventilation_pumping | 0.49 | **0.23** | (−0.3) | 0.105 | 0.120 | 0.88 |
| endo_bioconstruction_depth | 0.48 | **0.20** | (−0.3) | 0.068 | 0.076 | 0.92 |
| feeding_type | 0.55 | **0.18** | 0.11 | 0.080 | 0.089 | 0.90 |
| endo_bioconstruction_type | 0.49 | **0.18** | (−0.6) | 0.094 | 0.103 | 0.89 |
| substratum_depth_occupancy | 0.44 | 0.17 | 0.17 | 0.061 | 0.067 | 0.92 |

Bold: the better of the two models when the difference is at least 0.02. Values in brackets: sklearn's effect
traits converted to shares, not valid compositions (Section 3.6).

- **On average 54% of the noise ceiling.** Best: sexuality, life span, mobility (72–86% of their ceiling); weakest:
  feeding type, endo-bioconstruction type and substratum depth (R² 0.17–0.18, 34–39%).
- **The classifier wins on 13 of 17 traits**, and is the only valid model for the 4 effect traits. sklearn is better
  on abundance (0.28 vs 0.25) and mi (by 0.02), and equal on ir and substratum depth.
- **Calibration:** 90% intervals cover 0.86–0.94 of the stations per trait (0.90 overall). The indices, with the
  Beta likelihood, cover 0.91–0.94 (0.83–0.87 with the earlier two-class model). Slightly over-confident:
  posegrp and offspring development (0.86).
- **RMSE vs spread:** errors are 62–91% of the spread of the data (sexuality 0.071 vs 0.115; abundance 22 vs 25).
  Most of the variation between single stations stays unexplained, as the noise ceiling already says: replicate
  stations differ a lot from each other.
- **Same skill as the earlier 15-fold CV on 173 stations** (`gpc_hr_final`: R² 0.285, per-trait median 0.309;
  now 0.310): adding the 20 stations of the former test fold changes no conclusion.

---

## 5. Maps and projections

Code: [experiments/run_map.py](../experiments/run_map.py) (helpers in [benthic/maps.py](../benthic/maps.py)), one
job per period (`STAGE=maps`). Each job fits the model once on all 193 stations (about 3 min),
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
| Heatmap of all changes | `python experiments/plot_projection_summary.py --summary map_plots/hr_final_summary.csv --tag final` | `map_plots/projection_heatmap_HR_final.png` (every modality × scenario × decade; dot = confident in > 50% of cells), `projection_top_changes_HR_final.png` |
| Quick-looks of existing maps | `python experiments/plot_quicklooks.py final_maps/*.nc [--plot total_abundance mess …]` | `<map>_<variable>.png` next to each map, with the stations |
| Mean values, present and 4 futures | `python experiments/plot_mean_values.py --maps final_maps --tag final --out maps_mean_values` | one figure per trait, one row per period, a shared colour scale per modality |
| Comparison with Chevalier et al. (2025) | `python experiments/compare_chevalier.py --map final_maps/HR_ECE_hist_final.nc` | spatial Spearman correlations with their maps (Section 5.5) |
| Sensitivity and depth tests | `python experiments/analyze_projections.py --maps $MAPS/sensitivity/*.nc -o map_plots/sensitivity_summary.csv`, then `python experiments/plot_sensitivity.py --summaries map_plots/hr_final_summary.csv map_plots/sensitivity_summary.csv` | `map_plots/sensitivity_attribution.{png,csv}` (Section 5.6) |
| Maps, paper layout | `python experiments/plot_paper_figures.py --map <map>.nc --field future\|change\|uncertainty\|change_uncertainty [--hatch] [--hatch_mess] --out map_plots/final` | posegrp, offspring development, substratum depth, indices (+ abundance for uncertainty). `--hatch`: change not confident; `--hatch_mess`: MESS < 0 |

All map figures mark the sampled stations as white dots (`--no_stations` to hide them in the paper layout).
`$MAPS` = `final_maps` (new maps are written to `/gpfs/scratch/acad/bsmfc/fadobbat/maps` first). For the version with natural variability, use
`HR_ECE_ssp*_final_propagated_decadal.nc` and `--tag final_propagated_decadal`.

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

### 5.5 Comparison with Chevalier et al. (2025)

Chevalier et al. (*Sci. Rep.* 15:39076) mapped the same stations with a neural network and a GP regression, on the
hindcast grid. Their saved maps (`FOLDER_CHEVALIER_MAPS`) are for another trait set (FunctCompoBIOT), so only
spatial correlations are meaningful; modality-level comparisons mix different classification systems.
[compare_chevalier.py](../experiments/compare_chevalier.py) takes, for every cell of their grid, our present map
at the nearest wet cell (within 3 km; 15,541 cells of the NW shelf):
- their bioturbation and bio-irrigation potentials vs our mi, ir, de and abundance: Spearman **0.39–0.51**;
- their own NN and GPR maps agree at **0.53–0.56**, so our agreement with them is close to their two methods'
  agreement with each other.

Earlier, visually (Figs. 8–11 of the paper vs the same layout of our maps): opportunists and lecithotrophs at the
hypoxic shelf edge, episodic species in the south, bio-irrigation in a coastal band. Their effect traits are absolute
(density-weighted) values, ours are shares; they have no abundance map.

### 5.6 Which input drives the change: sensitivity and depth tests (pending)

`STAGE=sensitivity`: SSP5-8.5 2090–2100 with one input group changed at a time (temperature, its mean and its
winter minimum alone, oxygen, sCSED, POC flux, light), the others at their present value. `STAGE=depth`: the model
with the depth of the cell as a ninth input, fixed in the future: if warming still gives the same changes,
temperature carries information beyond depth. Commands in Section 5.3. With the earlier hindcast model (LR
bias-corrected inputs), temperature drove the epifauna / immobile / non-mixing shift and most of the abundance
decline, oxygen added about −8% to abundance, and the warming effect survived depth; this is to be redone with this
model, whose inputs now include the HR run's own oxygen decline.

---

## 6. How to run

**Rule: nothing long or multi-core on the login node.** Every computation is a Slurm job (account `bsmfc`,
partition `debug`), submitted by [cluster/jobs/launch.sh](../cluster/jobs/launch.sh) (its header lists the stages).
Python: `source ~/miniconda3/etc/profile.d/conda.sh && conda activate benthic`. Results (CSVs at the root, maps,
figures, logs) are not versioned.

```
# 0. Once: copy the HR run from /CECI (login node)
bash cluster/jobs/copy_hr_runs.sh

# 1. Features and their sigma, 5 periods (a few minutes)
STAGE=features bash cluster/jobs/launch.sh

# 2. Noise ceiling (login node, light)
python experiments/run_ceiling.py

# 3. Cross-validation (about 40 min), its checks, and the scores
STAGE=cv bash cluster/jobs/launch.sh           # gpc_hr_cv_*.csv
STAGE=shuffle bash cluster/jobs/launch.sh      # gpc_hr_cv_shuffle_*.csv
python experiments/cv_scores.py gpc_hr_cv
python experiments/summarize_lengthscales.py gpc_hr_cv

# 4. Maps: present and 4 futures, with the propagated version (about 20 min each)
STAGE=maps bash cluster/jobs/launch.sh

# 5. Sensitivity and depth tests (9 maps)
STAGE=sensitivity bash cluster/jobs/launch.sh
STAGE=depth bash cluster/jobs/launch.sh

# 6. Analysis and figures (login node, light): commands of Section 5.3
```

The launcher refuses to overwrite: set `NAME=` (CV stages) or `TAG=` (maps) for a new run.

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
  feeding type and substratum depth are weakly predicted (R² 0.17–0.18).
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
| [benthic/data/const.py](../benthic/data/const.py) | outputs and their groups; the inputs of the model (`MODEL_FEATURES`) |
| [benthic/data/climate.py](../benthic/data/climate.py) | run variables, `read_run_features`, `run_station_features` |
| [benthic/data/dataset.py](../benthic/data/dataset.py) | grouped folds (`input_groups`, `group_kfold`, `cv_splits`) |
| [benthic/model.py](../benthic/model.py) | the model (`CONFIG`, `fit_classifier`, `predict_classifier`) and the sklearn reference |
| [benthic/evaluation.py](../benthic/evaluation.py) | R² per trait, coverage, CRPS, noise ceiling |
| [benthic/maps.py](../benthic/maps.py), [benthic/plots.py](../benthic/plots.py) | map prediction, extrapolation layers (MESS), quick-look plots |
| [experiments/build_run_features.py](../experiments/build_run_features.py) | decadal inputs and σ from the daily run |
| [experiments/select_run_features.py](../experiments/select_run_features.py) | correlations and year-to-year noise of the candidate inputs |
| [experiments/run_ceiling.py](../experiments/run_ceiling.py) | noise ceiling |
| [experiments/run_gp_classifier.py](../experiments/run_gp_classifier.py) | cross-validation, shuffle test |
| [experiments/cv_scores.py](../experiments/cv_scores.py) | R² and RMSE per trait and output |
| [experiments/summarize_lengthscales.py](../experiments/summarize_lengthscales.py) | which inputs every trait uses |
| [experiments/run_map.py](../experiments/run_map.py) | maps (present, futures, propagated version, sensitivity test) |
| [experiments/analyze_projections.py](../experiments/analyze_projections.py) | summary of the changes, Schoener's D, MESS statistics |
| [experiments/plot_projection_summary.py](../experiments/plot_projection_summary.py) | heatmap and top changes |
| [experiments/plot_mean_values.py](../experiments/plot_mean_values.py) | mean values of every trait, present and futures |
| [experiments/plot_quicklooks.py](../experiments/plot_quicklooks.py) | quick-look PNGs of existing maps, with the stations |
| [experiments/plot_paper_figures.py](../experiments/plot_paper_figures.py) | maps in the layout of Chevalier et al. (2025), values, changes, uncertainty |
| [experiments/plot_sensitivity.py](../experiments/plot_sensitivity.py) | attribution of the change to its drivers |
| [experiments/compare_chevalier.py](../experiments/compare_chevalier.py) | spatial correlation with the maps of Chevalier et al. (2025) |
| [cluster/jobs/launch.sh](../cluster/jobs/launch.sh) | every computation as Slurm jobs |

**Results** (not versioned)

| Path | Content |
|---|---|
| `/gpfs/scratch/acad/bsmfc/fadobbat/run_features/*.nc` | decadal inputs and σ of the 5 periods |
| `gpc_hr_cv_*.csv` (repository root) | cross-validation: per output, per trait, per fold, per station (`_predictions.csv`), lengthscales, scores |
| `ceiling_traits.csv`, `ceiling_outputs.csv` | noise ceiling |
| `final_maps/HR_ECE_*_final*.nc`, `final_maps/*.png` | final maps (1.4 GB) and their quick-looks |
| `map_plots/` | summaries and figures |

---

## 9. Why these choices

The experiments behind the model, in short. Runs before December used the hindcast inputs (11 inputs, 146 groups);
their numbers are not comparable to Section 4 but the conclusions on the model carried over.

1. **One model per trait, not a joint model.** An exact multitask GP on isometric log-ratios (learned task
   covariance, optionally correlated noise) did not beat independent models, and log-ratios need a zero
   replacement that distorts rare modalities.
2. **A classifier rather than one regression per modality.** The softmax keeps compositions valid; the sklearn GP,
   one output at a time, gives negative shares, and its effect traits converted to shares reach R² of −3 to −35.
3. **Regularization, found with the shuffle test.** The first classifier fitted pure noise (training R² 0.25 on
   shuffled outputs, sklearn 0.04; validation R² peaked after 100–150 steps). A learned per-station nugget collapsed
   to τ ≈ 0.035 (N already absorbs station noise). What worked: lengthscales shared by the modalities of a trait,
   a log-normal prior on them, and an **exponential** amplitude prior (a log-normal one around 1 forbade flat
   functions and made up structure on noise): training R² on shuffled outputs 0.019 (sklearn 0.030). A narrower
   prior (log-sd 0.3) gave nothing; a Student-t likelihood for abundance failed (exp of heavy tails).
4. **Inputs** (CV on the HR run, 15 folds on the 173 stations outside the former test fold; R² over the 55 outputs):

   | Inputs | σ in training | R² | sklearn |
   |---|---|---|---|
   | new7: means only, \|ρ\| < 0.9 (temperature, oxygen, hypoxia days, POC, PAR, POC flux, bottom stress) | yes / no | 0.261 / 0.265 | 0.273 |
   | new7 + sCSED | no | 0.268 | 0.268 |
   | **the 8 inputs of the model** | no | **0.285** | 0.293 |
   | the 8 + salinity | no | 0.286 | 0.290 |
   | the 8 + hypoxia days | no | 0.280 | 0.293 |
   | the 8 | yes | 0.263 | 0.292 |

   The minima and the oxygen variability carry skill that hypoxia days, POC and bottom stress don't replace;
   salinity adds nothing (and was excluded by decision); sediment type was never used by any model.
5. **No input uncertainty in training.** Giving the GP the year-to-year σ of every input (expected RBF kernel)
   cost 0.02 in R² and lowered 12 of 17 traits, with no gain in coverage: it blurs exactly the minima, which have
   the largest year-to-year σ (winter temperature: 0.83 of its spread across stations). The uncertainty is
   propagated at prediction time instead (Section 5.2).
6. **Beta likelihood for the indices.** As two-class compositions, de, mi, ir and dep had over-confident intervals
   (coverage 0.83–0.87): binomial noise shrinks near 0 and 1. Beta and logit-Gaussian both fixed it (0.91–0.94)
   with R² within ±0.02; Beta was kept (calibrated, CRPS as before, the standard model of a variable on [0, 1]).
7. **Trained on the run's present, not on the hindcast.** Projecting a hindcast-trained model with the raw HR
   futures mixed the climate signal with the run's offset from the reanalysis (winter oxygen minimum 167 in the
   hindcast but already 126 in SSP1-2.6 2040–2050). Training on ECE_hist removes that offset; the cost in skill is
   0.285 vs 0.308 R², from the change of training data, not of inputs.
