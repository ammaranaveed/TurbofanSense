# TurbofanSense

**Understanding Engine Degradation Through Deep Learning**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-3.18-0194E2?logo=mlflow&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-5.1-5A67D8)
![License](https://img.shields.io/badge/License-MIT-green)
![FastAPI](https://img.shields.io/badge/FastAPI-NumPy-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-Vite-61DAFB?logo=react&logoColor=black)

Predictive maintenance and Remaining Useful Life (RUL) estimation for simulated
turbofan engines, built from scratch with **PyTorch**, tracked with **MLflow**
and tuned with **Optuna**. The project runs completely on a laptop CPU.

![TurbofanSense architecture](docs/architecture.png)

## Table of contents

1. [Overview](#overview)
2. [Highlights](#highlights)
3. [Results](#results)
4. [Dataset](#dataset)
5. [Project structure](#project-structure)
6. [Getting started](#getting-started)
7. [Usage](#usage)
8. [Web app, API & deployment](#web-app-api--deployment)
9. [Methodology](#methodology)
10. [Experiment tracking with MLflow](#experiment-tracking-with-mlflow)
11. [Testing](#testing)
12. [Limitations](#limitations)
13. [Future work](#future-work)
14. [References and attribution](#references-and-attribution)
15. [License](#license)


## Overview

Aircraft engines are monitored by many sensors. As an engine wears out, the
readings drift. The goal of this project is to read the recent sensor history of
an engine and estimate **how many operating cycles it can still run before it
reaches its end-of-life condition**. This number is called the Remaining Useful
Life (RUL). Knowing it lets maintenance be planned just in time instead of on a
fixed schedule.

Technically this is a **time-series regression** problem:

* input: the last `W` cycles of sensor readings, a tensor of shape `(batch, W, features)`
* output: one number per engine, the predicted RUL in cycles

## Highlights

* Three PyTorch architectures written from scratch: **MLP**, **1D-CNN** and **LSTM**,
  with one shared training engine (manual loop: `zero_grad`, `backward`, `step`,
  gradient clipping, early stopping, best-checkpoint saving).
* Complete time-series pipeline: RUL targets with a cap, engine-wise validation split,
  operating-condition-aware normalisation (KMeans) for FD002/FD004, constant-sensor
  removal, sliding windows and padding of short test engines.
* **Leakage-safe by design**: every scaler, KMeans model and sensor selection is fitted on
  training engines only. The official test set is never used for tuning, early stopping or model choice.
* **Four-subset benchmark** (FD001-FD004 x 3 models) with parent/child runs in MLflow and an
  automatic comparison report.
* **Optuna** search (TPE, persistent SQLite study) over 7 hyperparameters, logged as nested MLflow runs.
* **MLflow Model Registry**: the best model of every subset is chosen by validation RMSE and
  registered as `TurbofanSense-RUL` with aliases such as `champion_fd001`.
* Prediction script that reloads the registered model and its preprocessing **in a fresh Python process**.
* Over 150 automated tests, including an end-to-end smoke test, MLflow logging/reload tests and a
  subprocess test of the prediction script.
* **FastAPI + NumPy serving layer** (`api/`) using an exported bundle (`api/bundle/`) without PyTorch or MLflow at inference time[cite: 5].
* **React + Vite dashboard** (`frontend/`) deployed on Vercel (`https://turbofan-sense.vercel.app`).
* **181 automated tests** passing in the full pytest suite, including API and CLI entry-point tests.  

## Results

All numbers below are measured results from this repository
(`reports/results/`). Test metrics use the **official NASA test labels** (the last window of each test engine).
Models were chosen by **validation** RMSE, never by test RMSE.

### Benchmark with default hyperparameters (`configs/config.yaml`)

Test RMSE in cycles (lower is better):

| Subset | MLP | 1D-CNN | LSTM | Best by validation |
|---|---|---|---|---|
| FD001 | 15.70 | 15.75 | **14.99** | LSTM |
| FD002 | 27.74 | 28.50 | **27.47** | LSTM |
| FD003 | 15.08 | 15.59 | **14.16** | LSTM |
| FD004 | 27.71 | **26.92** | 27.04 | LSTM |

![Benchmark RMSE](reports/figures/benchmark_test_rmse.png)

Validation RMSE (used for model selection):

| Subset | MLP | 1D-CNN | LSTM |
|---|---|---|---|
| FD001 | 13.83 | 14.58 | **13.14** |
| FD002 | 15.92 | 17.07 | **15.26** |
| FD003 | 12.36 | 12.50 | **10.64** |
| FD004 | 15.88 | 18.38 | **15.80** |

What the numbers say, and what they do not:

* The LSTM has the lowest **validation** RMSE on every subset, but the differences in **test** RMSE
  between the three models are small (often below one cycle) and come from a single seed.
  The CNN even has the lowest test RMSE on FD004, and the CNN/MLP have better NASA scores on
  some subsets. No model wins on every metric.
* **Operating conditions matter a lot:** the mean test RMSE is about 14.6-15.7 on the
  single-condition subsets (FD001, FD003) and about 27.3-27.7 on the six-condition subsets
  (FD002, FD004).
* **Fault modes** showed no clear effect in these runs (mean test RMSE 21.2-22.1 with one fault mode
  and 20.6-21.4 with two). This is only a descriptive observation, because the groups also differ
  in operating conditions.
* Validation RMSE is lower than test RMSE because validation uses every window of the held-out
  engines (many easy early-life windows), while the test set uses only the **last** window of each
  engine, scored against the uncapped official labels.

Full tables, including MAE, NASA score and training time: `reports/results/benchmark_summary.md`.

### Hyperparameter tuning (Optuna, LSTM on FD001, 12 trials)

| | Validation RMSE | Test RMSE | Test MAE | Test NASA score |
|---|---|---|---|---|
| Default settings | 13.14 | **14.99** | 11.46 | 432.3 |
| Tuned settings | **10.81** | 15.68 | **11.16** | **328.3** |

Best parameters: learning rate 0.00206, weight decay 0.000482, batch size 128, hidden size 32,
2 layers, dropout 0.3, window size 50.

Tuning lowered the validation RMSE by 2.33 cycles and improved test MAE and NASA score, but the test
RMSE is 0.69 cycles higher. With only 100 test engines and one seed, this is within what noise can
explain, so both numbers are reported. Because the registered model is chosen by validation RMSE, the
**tuned LSTM is registered as version 1 for FD001**. Note that models with different window sizes are
validated on slightly different sets of windows.

![Optuna history](reports/figures/optuna_history_FD001_lstm.png)
![Optuna importance](reports/figures/optuna_importance_FD001_lstm.png)

### Final FD001 model (tuned LSTM)

| Training curves | Predicted vs actual RUL |
|---|---|
| ![curves](reports/figures/final_training_curves.png) | ![scatter](reports/figures/final_predicted_vs_actual.png) |

| Residuals (predicted - actual) | Per-engine prediction |
|---|---|
| ![residuals](reports/figures/final_residuals.png) | ![per engine](reports/figures/final_per_engine_rul.png) |

Model selection tables per subset: `reports/results/model_selection_FD00X.md`.

## Dataset

**NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set.** The data is **simulated**, not
recorded from real engines. Each row contains an engine id, a cycle number, 3 operational settings
and 21 sensor readings (26 columns). Verified from the real files with `scripts/inspect_data.py`:

| Subset | Train engines | Test engines | Operating conditions | Fault modes | Train rows | Test rows |
|---|---|---|---|---|---|---|
| FD001 | 100 | 100 | 1 | 1 | 20,631 | 13,096 |
| FD002 | 260 | 259 | 6 | 1 | 53,759 | 33,991 |
| FD003 | 100 | 100 | 1 | 2 | 24,720 | 16,596 |
| FD004 | 249 | 248 | 6 | 2 | 61,249 | 41,214 |

* `train_FD00X.txt`: engines run until failure (full run-to-failure trajectories).
* `test_FD00X.txt`: trajectories that stop before failure.
* `RUL_FD00X.txt`: the true remaining life at the last observed cycle of every test engine.

The raw data is not committed (see `data/README.md`). No missing values or duplicate rows were found.

## Project structure

```
TurbofanSense/
├── configs/config.yaml          all settings in one place
├── data/                        raw/ and processed/ (not committed), README.md
├── docs/architecture.png
├── reports/
│   ├── figures/                 benchmark, Optuna and final-model plots
│   └── results/                 inspection report, benchmark, tuning and selection reports
├── scripts/
│   ├── check_env.py  inspect_data.py  prepare_data.py  trace_batch.py
│   └── train.py  benchmark.py  tune.py  register_model.py  predict.py
├── src/
│   ├── data/          loader.py  preprocessing.py  dataset.py
│   ├── models/        base.py  mlp.py  cnn.py  lstm.py
│   ├── training/      trainer.py  evaluator.py  early_stopping.py  pipeline.py  benchmark.py
│   ├── optimization/  optuna_tuner.py
│   ├── tracking/      mlflow_logger.py  registry.py
│   ├── inference/     predictor.py
│   └── utils/         config.py  metrics.py  visualization.py  reporting.py  reproducibility.py
├── tests/                       pytest suite
├── main.py                      one entry point for every step
├── pytest.ini  requirements.txt  LICENSE
```

## Getting started

Requirements: Windows, macOS or Linux, **Python 3.12**, Git. No GPU is needed; PyTorch is installed in
its CPU build. Commands below are for Windows PowerShell.

```powershell
git clone https://github.com/ammaranaveed/TurbofanSense.git
cd TurbofanSense
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py check
```

`python main.py check` prints the Python, PyTorch, MLflow and Optuna versions, confirms that no CUDA
device is used and ends with `ALL CHECKS PASSED`.

### Get the data

1. Download `CMAPSSData.zip` from the NASA data portal:
   <https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data>
2. Put it into `data/raw/` and extract it there. You need the 12 files `train_FD00X.txt`,
   `test_FD00X.txt` and `RUL_FD00X.txt`.
3. Verify and inspect: `python main.py inspect`

## Usage

Every command can also be started with `python scripts/<name>.py`.

| Step | Command | What it does |
|---|---|---|
| Inspect data | `python main.py inspect` | Checks the 12 files, writes the report and figures |
| Prepare arrays | `python main.py prepare --subset all` | Builds the windowed arrays |
| Trace shapes | `python main.py trace` | Prints the tensor shape after every layer for one real batch |
| Train one model | `python main.py train --subset FD001 --arch lstm` | Trains, evaluates and logs to MLflow |
| Benchmark | `python main.py benchmark` | MLP, CNN and LSTM on FD001-FD004, writes the comparison report |
| Tune | `python main.py tune --trials 12` | Optuna search (resumable), then a final tuned run |
| Register | `python main.py register --subset all` | Picks the best model per subset and registers it |
| Predict | `python main.py predict --subset FD001 --engine 34` | Reloads the registered model in a fresh process |
| MLflow UI | `python main.py ui` | Opens the tracking UI at <http://127.0.0.1:5000> |
| Tests | `python main.py test` | Runs the full test suite |

Useful variations:

```powershell
python main.py predict --subset FD001 --all-test          # all test engines + RMSE, MAE, NASA score
python main.py predict --subset FD001 --input engine.txt  # your own sensor history (24 or 26 columns)
python main.py benchmark --subsets FD001 --epochs 3 --no-mlflow   # quick check
python main.py tune --trials 2 --no-final                 # short pilot
```

The default benchmark took about 30 minutes on a laptop CPU in our runs (the LSTM needed roughly 2-5 minutes
per subset); a single FD001 training takes a couple of minutes.

## Web app, API & deployment

The repository includes a FastAPI serving backend (`api/`) and a React + Vite dashboard (`frontend/`). Full hosting notes are in [DEPLOYMENT.md](DEPLOYMENT.md)[cite: 5].

### Run locally

```powershell
# Terminal 1: FastAPI backend
cd api
pip install -r requirements.txt
uvicorn main:app --reload              # [http://127.0.0.1:8000](http://127.0.0.1:8000) (/docs, /api/health)

# Terminal 2: React/Vite frontend
cd frontend
copy .env.example .env                 # points VITE_API_URL at [http://127.0.0.1:8000](http://127.0.0.1:8000)
npm install
npm run dev                            # http://localhost:5173

```
## Methodology

**RUL target.** For a training engine: `RUL = last cycle - current cycle`, clipped at 125 cycles.
In the early life of an engine no degradation is visible, so "300 cycles left" and "200 cycles left"
look the same to the sensors; the cap makes the target learnable.

**Validation split.** Whole engines are split 80/20 (not windows). Overlapping windows of the same engine
never appear in both training and validation.

**Normalisation.** FD001/FD003: one global standardisation. FD002/FD004: KMeans (6 clusters) on the three
operational settings finds the operating regime of every row, and every sensor is standardised inside its
own regime. Sensors that stay constant are removed (15, 17, 16 and 17 sensors are kept in FD001-FD004).
All of this is fitted on the training engines only.

**Windows.** The last `W` cycles form one sample, shape `(W, features)`, labelled with the RUL of the last
cycle. The default is `W = 30`, stride 1. For the official test set only the last window of each engine is
used, because the RUL file gives the label for the last observed cycle. Test engines with fewer than `W`
cycles (6 in FD002, 11 in FD004) are padded at the front by repeating their first observation.

**Models.** MLP (flatten, Linear-ReLU-Dropout blocks), 1D-CNN (Conv1d blocks with max-pooling and a
fully connected head) and LSTM (last time step, fully connected head). All take `(batch, W, features)` and
return `(batch,)`.

**Training.** Adam, mean squared error, batch size 128, weight decay 1e-4, gradient clipping at 1.0, at most
60 epochs, early stopping with patience 10, best weights restored. Seeds are fixed.

**Metrics.** With the error `d = predicted - actual`: RMSE, MAE and the NASA asymmetric score
(`exp(-d/13) - 1` if `d < 0`, else `exp(d/10) - 1`, summed over engines). Late predictions (`d > 0`) are
punished harder than early ones. Predictions are clipped at zero.

**Model selection.** The candidate with the lowest validation RMSE is registered. Test results are only
reported.

## Experiment tracking with MLflow

* Experiment `TurbofanSense_Experiments`, SQLite backend (`mlflow.db`), artifacts in `mlartifacts/`.
* **Benchmark:** one parent run per subset (`FD001-benchmark`) with child runs `FD001-mlp`, `FD001-cnn`,
  `FD001-lstm`, plus a `benchmark-summary` run holding the comparison files.
* **Optuna:** a parent run `FD001-optuna-lstm` with one nested run per trial and a final `...-tuned` run.
* **Logged per run:** parameters, per-epoch training/validation loss, RMSE, MAE, NASA score, best epoch,
  training time, plots, evaluation report, per-engine results, preprocessing objects, the best checkpoint
  and the model itself.
* **Registry:** model `TurbofanSense-RUL`, one version per subset, aliases `champion_fd001` ...
  `champion_fd004` (and `champion` for FD001), tagged with subset, architecture and validation/test metrics.

Start the UI with `python main.py ui` and open <http://127.0.0.1:5000>.

## Testing

```powershell
python main.py test
```

The suite covers data loading, RUL generation, normalisation without leakage, windows and padding, Dataset
and DataLoader shapes, all three models (shapes, gradients, the ability to overfit a tiny batch), metrics
(hand-calculated values), the training loop and early stopping, MLflow logging and model reload,
benchmark parent/child runs, Optuna (including a check that the test set is never touched during tuning),
the registry and a fresh-process prediction test. Tests that need the NASA files are skipped
automatically when the data is missing.

## Limitations

* The data is simulated; real engines are noisier and less standardised.
* One seed per experiment and only 100-259 test engines per subset, so small differences between models
  are not statistically established.
* A model is trained per subset; a model for FD001 cannot be used for FD004 (different preprocessing).
* Validation and test scores differ in construction (all windows vs. last window), and models with
  different window sizes are validated on slightly different window sets.
* Only the LSTM on FD001 was tuned; the other subsets use default hyperparameters.
* No prediction uncertainty is produced.
* The logged model is stored with pickle; loading it requires the same version of this code.
* The frontend is hosted on Vercel while the FastAPI backend is currently run locally rather than permanently deployed.

## Future work

* Repeat experiments over several seeds and report confidence intervals.
* Tune the other subsets, and try attention/Transformer models.
* Uncertainty estimates (quantile or ensemble predictions) and a loss that follows the NASA score.
* A FastAPI service and a web dashboard on top of the registered models.

## References and attribution

* A. Saxena and K. Goebel (2008). *Turbofan Engine Degradation Simulation Data Set*. NASA Ames Prognostics
  Data Repository. <https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data>
* A. Saxena, K. Goebel, D. Simon, N. Eklund (2008). *Damage Propagation Modeling for Aircraft Engine
  Run-to-Failure Simulation.* International Conference on Prognostics and Health Management (PHM08).
* PyTorch, MLflow, Optuna, scikit-learn, pandas, NumPy, Matplotlib.

## License

MIT, see [LICENSE](LICENSE). The NASA data set is distributed by NASA under its own terms.
