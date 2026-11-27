<p align="center">
  <img src="README_Front_Image.png" alt="Feasible Curve Search" width="88%" />
</p>

<h1 align="center">Feasible Curve Search</h1>

<p align="center"><strong>A heavy-ball-type curve search method for smooth convexly constrained optimization</strong></p>

<p align="center">
  <a href="https://www.python.org/downloads/release/python-3130/"><img src="https://img.shields.io/badge/Python-%E2%89%A5%203.13-3776AB?logo=python&logoColor=white" alt="Python 3.13 or newer"></a>
  <a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/License-Apache%202.0-orange.svg" alt="Apache 2.0 license"></a>
</p>

This repository implements the **Feasible Curve Search (FCS)** methodology for smooth optimization problems with convex constraints. Problems can be loaded from CUTEst or from optional local logistic-regression datasets. The datasets are not included in this repository.

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Run one problem](#run-one-problem)
- [Run the experiment batch](#run-the-experiment-batch)
- [Configuration](#configuration)

## Requirements

- Python 3.13 or newer. The project was checked with Python 3.13.7.
- Python packages: `numpy`, `scipy`, `joblib`, `tabulate`, `pycutest` and `gurobipy`.
- The [CUTEst collection](https://github.com/ralna/CUTEst), installed and configured for [PyCUTEst](https://github.com/jfowkes/pycutest), to run CUTEst problems.
- The [Gurobi Optimizer](https://www.gurobi.com/) and a valid license for projections used by the `Ell` and `Com` constraints.

`gurobipy` is imported by the application, so install it even when running only `Box` or `L1` problems. Those two constraints use their own projection implementations and do not require a Gurobi license for projection.

## Installation

Create and activate a Python environment, then install the packages used directly by the code:

```bash
conda create -n fcs python=3.13
conda activate fcs
python -m pip install numpy scipy joblib tabulate pycutest gurobipy
```

PyCUTEst also needs a working CUTEst installation; follow its installation instructions for your platform before running CUTEst problem names.

## Run one problem

Use `main.py` to run a single problem. The `--problem` value can be a problem name from CUTEst or the name of a dataset directory under `lr_problems/`.

To run a logistic-regression problem, download its folder from the [PGMM problem datasets](https://github.com/DiegoScuppa/PGMM/tree/main/ball_constraints/problems) and place it under `lr_problems/`. Keep the dataset name for both the directory and the `.mat` file; for example:

```text
lr_problems/
  a1a/
    a1a.mat
```

The published repository leaves `lr_problems/` empty; downloaded datasets stay local. Get the required datasets before running a logistic-regression example or the full experiment batch.

```bash
python main.py --help
python main.py --problem BDEXP --constraint Box
python main.py --problem w1a --constraint Com --seed 0
```

Arguments:

| Argument | Meaning |
| --- | --- |
| `--problem` | Required problem or logistic-regression dataset name. |
| `--constraint` | Constraint to use. CUTEst problems support only `Box` (the default); logistic-regression problems support `L1`, `Ell` or `Com`. |
| `--seed` | Integer seed used to choose a randomized initial point. Required for logistic-regression constraints, which are built using a stationary-point reference; optional for CUTEst with `Box`. |

## Run the experiment batch

Run all problem/constraint combinations configured in `config.py`:

```bash
python run_all.py
```

The batch runs sequentially by default and may take a long time. It writes the combined results to `logs/results_log.log` (or the configured log name). If that combined log already exists, the batch skips execution.

## Configuration

Edit `config.py` to select the CUTEst and logistic-regression problem lists, constraints, random seeds, iteration limits and gradient tolerance. Set `PARALLEL = True` to run the batch through Joblib, and change `LOG_FILE_NAME` to choose the results log name.

## Contact

[Federica Donnini](https://webgol.dinfo.unifi.it/pages/federica_donnini/) and [Pierluigi Mansueto](https://webgol.dinfo.unifi.it/pages/pierluigi_mansueto/)<br>
Global Optimization Laboratory ([GOL](https://webgol.dinfo.unifi.it/))<br>
University of Florence<br>
Email: federica dot donnini at unifi dot it, pierluigi dot mansueto at unifi dot it