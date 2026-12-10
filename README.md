<hr>
<p  align="center">
<b  style="font-size:1vw;">Benthic Traits Mapping</b>
</p>
<hr>

This repository contains the code for the paper **Predicting benthic functions and sensitivity across the Black Sea seascapes**.

The functional traits of the macrobenthos of the NW Black Sea shelf (193 stations, 55 outputs in 17 traits) are
mapped today and projected to 2040–2050 and 2090–2100 (SSP1-2.6, SSP5-8.5) with one Gaussian-process model per
trait, trained on the present of a high-resolution climate run (EC-Earth, NW shelf) and applied to its futures.
The model, its evaluation and how to rerun everything are described in [docs/HR_MODEL.md](docs/HR_MODEL.md).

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
| [benthic](benthic) | the package: paths (`config`), outputs and inputs (`data`), the model (`model.py`), metrics (`evaluation.py`), maps (`maps.py`, `plots.py`) |
| [experiments](experiments) | one script per step: features of the climate run, cross-validation, noise ceiling, maps, analysis and figures |
| [cluster/jobs](cluster/jobs) | Slurm jobs: `launch.sh` runs every computation, stage by stage |
| [docs](docs) | the description of the model and of its results |
