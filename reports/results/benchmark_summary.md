# TurbofanSense benchmark summary

All numbers are measured results from `scripts/benchmark.py`. Every model uses the same preprocessing, window size and default hyperparameters from `configs/config.yaml` (no tuning yet). Validation uses held-out training engines; the test columns use the official NASA test labels and are for final reporting only.

## Test RMSE (cycles, lower is better)

| subset | mlp | cnn | lstm |
|---|---|---|---|
| FD001 | 15.70 | 15.75 | 14.99 |
| FD002 | 27.74 | 28.50 | 27.47 |
| FD003 | 15.08 | 15.59 | 14.16 |
| FD004 | 27.71 | 26.92 | 27.04 |

## Test MAE (cycles)

| subset | mlp | cnn | lstm |
|---|---|---|---|
| FD001 | 12.05 | 12.28 | 11.46 |
| FD002 | 18.38 | 19.81 | 17.93 |
| FD003 | 10.77 | 11.95 | 10.52 |
| FD004 | 19.56 | 19.62 | 19.30 |

## Test NASA score (lower is better; sum over test engines, so it grows with engine count)

| subset | mlp | cnn | lstm |
|---|---|---|---|
| FD001 | 396.0 | 359.7 | 432.3 |
| FD002 | 10,273.1 | 12,036.0 | 9,045.4 |
| FD003 | 443.6 | 364.1 | 333.5 |
| FD004 | 5,749.4 | 4,895.0 | 6,111.2 |

## Validation RMSE (used to choose the best model)

| subset | mlp | cnn | lstm |
|---|---|---|---|
| FD001 | 13.83 | 14.58 | 13.14 |
| FD002 | 15.92 | 17.07 | 15.26 |
| FD003 | 12.36 | 12.50 | 10.64 |
| FD004 | 15.88 | 18.38 | 15.80 |

## Best model per subset (chosen by validation RMSE)

| subset | architecture | val_rmse | test_rmse | test_mae | test_nasa_score |
|---|---|---|---|---|---|
| FD001 | lstm | 13.14 | 14.99 | 11.46 | 432.33 |
| FD002 | lstm | 15.26 | 27.47 | 17.93 | 9,045.44 |
| FD003 | lstm | 10.64 | 14.16 | 10.52 | 333.53 |
| FD004 | lstm | 15.80 | 27.04 | 19.30 | 6,111.22 |

## Mean test RMSE by number of operating conditions

| operating_conditions | mlp | cnn | lstm |
|---|---|---|---|
| 1 | 15.39 | 15.67 | 14.58 |
| 6 | 27.73 | 27.71 | 27.26 |

## Mean test RMSE by number of fault modes

| fault_modes | mlp | cnn | lstm |
|---|---|---|---|
| 1 | 21.72 | 22.13 | 21.23 |
| 2 | 21.40 | 21.25 | 20.60 |

## Training cost

| subset | mlp | cnn | lstm |
|---|---|---|---|
| FD001 | 48.2 | 47.0 | 109.5 |
| FD002 | 63.3 | 115.4 | 216.9 |
| FD003 | 55.8 | 62.6 | 153.3 |
| FD004 | 117.9 | 136.5 | 259.8 |
(seconds on CPU)
