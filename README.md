# TurbofanSense

**Understanding Engine Degradation Through Deep Learning**

Predictive maintenance and Remaining Useful Life (RUL) estimation of simulated
turbofan engines using **PyTorch**, **MLflow** and **Optuna**.

## Problem statement

Given the recent sensor history of an aircraft engine, estimate how many
operational cycles remain before it reaches its end-of-life condition. This is
a time-series regression problem.

## Dataset

NASA C-MAPSS Turbofan Engine Degradation Simulation (FD001-FD004). Each row has
an engine id, a cycle number, 3 operational settings and 21 sensor readings.
The raw data is not committed; see [data/README.md](data/README.md).

| Subset | Train engines | Test engines | Operating conditions | Fault modes |
|--------|--------------:|-------------:|---------------------:|------------:|
| FD001  | 100 | 100 | 1 | 1 |
| FD002  | 260 | 259 | 6 | 1 |
| FD003  | 100 | 100 | 1 | 2 |
| FD004  | 249 | 248 | 6 | 2 |

Engine counts were verified from the real files
(see `reports/results/dataset_inspection.md`).

**Attribution:** A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation
Simulation Data Set", NASA Ames Prognostics Data Repository. Saxena, Goebel,
Simon, Eklund (2008), "Damage Propagation Modeling for Aircraft Engine
Run-to-Failure Simulation", PHM08.

## Technologies

Python 3.12, PyTorch (CPU), MLflow, Optuna, scikit-learn, pandas, NumPy,
Matplotlib, Seaborn, pytest.

## Installation (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/check_env.py
```

## Project status

Work in progress. Results, MLflow instructions and evaluation methodology are
added as each phase is completed.