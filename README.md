<img  src="assets/header.gif"  />

<hr>
<p  align="center">
<b  style="font-size:1vw;">Installation</b>
</p>
<hr>

To set-up everything, it is necessary to have access to a [Slurm](https://slurm.schedmd.com) cluster and to install the [benthic](benthic) module as a package. First, create a new Python environment, for example with [conda](https://docs.conda.io).

```
conda create -n benthic python=3.11
conda activate benthic
```

Then, install the [benthic](benthic) module as an [editable](https://pip.pypa.io/en/latest/topics/local-project-installs) package with its dependencies.

```
pip install --editable .[all] --extra-index-url https://download.pytorch.org/whl/cpu
```

Optionally, we provide [pre-commit hooks](pre-commit.yml) to automatically detect code issues.

```
pre-commit install --config pre-commit.yml
```

<hr>
<p  align="center">
<b  style="font-size:1vw;">Experiments</b>
</p>
<hr>

The paths to the stations and to the high-resolution climate run are set in [config](benthic/config/__init__.py). From the root of the repository, every script submits its jobs to Slurm with [dawgz](https://github.com/francois-rozet/dawgz). First, the decadal inputs of the climate run, for the present and the four futures.

```
python experiments/inputs/build_run_features.py
```

Then, the training, validation and testing of the four models by nested grouped k-fold, and the final Gaussian process with its maps.

```
python experiments/training/train.py -c experiments/training/configs/train.yml
```

Finally, once these jobs are done, the scores, the diagnostics and the figures of the paper, in [results](experiments/diagnostics).

```
python experiments/results.py -c experiments/training/configs/train.yml
```

Optionally, the permutation importance of the inputs of the Gaussian process.

```
python experiments/diagnostics/permutation.py -c experiments/training/configs/train.yml
```
