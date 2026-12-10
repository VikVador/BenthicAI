<hr>
<p  align="center">
<b  style="font-size:1vw;">Benthic Traits Mapping</b>
</p>
<hr>

This repository contains the code for the paper **Predicting benthic functions and sensitivity across the Black Sea seascapes**.

The functional traits of the macrobenthos of the NW Black Sea shelf (193 stations, 55 outputs in 17 traits) are
mapped today and projected to 2040–2050 and 2090–2100 (SSP1-2.6, SSP5-8.5) with one Gaussian-process model per
trait, trained on the present of a high-resolution climate run (EC-Earth, NW shelf) and applied to its futures.
Four models are compared by nested grouped k-fold (a linear model, a random forest, a GP on the 5 means of the inputs and
the GP on the 8 inputs); the GP on the 8 inputs is then fitted on all the stations and projected. The history of the
model (choice of the inputs, earlier pipeline) is in [docs/HR_MODEL.md](docs/HR_MODEL.md).

<hr>
<p  align="center">
<b  style="font-size:1vw;">Installation</b>
</p>
<hr>

The computations run on a [Slurm](https://slurm.schedmd.com) cluster. Create a Python environment, for example
with [conda](https://docs.conda.io),

```
conda create -n benthic python=3.11
conda activate benthic
```

then install the [benthic](benthic) module as an [editable](https://pip.pypa.io/en/latest/topics/local-project-installs) package with its dependencies.

```
pip install --editable .[all] --extra-index-url https://download.pytorch.org/whl/cpu
```

Optionally, we provide [pre-commit hooks](pre-commit.yml) to automatically detect code issues.

```
pre-commit install --config pre-commit.yml
```

<hr>
<p  align="center">
<b  style="font-size:1vw;">Organization</b>
</p>
<hr>

| Folder | Content |
|---|---|
| [benthic](benthic) | the package: paths (`config`), stations, traits and splits (`data`), the models (`models/gp.py`, `models/baselines.py`), metrics (`evaluation.py`) |
| [experiments/inputs](experiments/inputs) | the decadal input features of the climate run (already computed, in `FOLDER_RUN_FEATURES`) |
| [experiments/training](experiments/training) | `train.py` and its configuration: nested k-fold of the 4 models, final GP and its maps (Slurm jobs with [dawgz](https://github.com/francois-rozet/dawgz)) |
| [experiments/diagnostics](experiments/diagnostics) | `tables.py` (scores) and `figures.py` (maps), and their `results` |
| [cluster/jobs](cluster/jobs) | copy of the climate run to /gpfs, Jupyter job |
| [docs](docs) | the history of the model |

<hr>
<p  align="center">
<b  style="font-size:1vw;">Usage</b>
</p>
<hr>

From the root of the repository, in the `benthic` environment:

```
python experiments/training/train.py -c experiments/training/configs/train.yml   # submits every job
python experiments/diagnostics/tables.py                                         # metrics_test.csv, metrics_validation.csv
python experiments/diagnostics/figures.py                                        # needs cartopy
```

Results go to `experiments/diagnostics/results`: `splits.csv`, the predictions of every fold, the tables, the maps
(`maps/<scenario>_<period>.nc`, mean and standard deviation of every output) and the figures.
