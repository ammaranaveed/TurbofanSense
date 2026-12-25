# Tuning summary: LSTM on FD001

Trials finished: 12 (objective: validation RMSE, test set not used).

## Best hyperparameters

| parameter | value |
|---|---|
| learning_rate | 0.00205757779723065 |
| weight_decay | 0.0004822365705218565 |
| batch_size | 128 |
| hidden_size | 32 |
| num_layers | 2 |
| dropout | 0.30000000000000004 |
| window_size | 50 |

## Default settings vs tuned settings

| | validation RMSE | test RMSE | test MAE | test NASA score |
|---|---|---|---|---|
| default (benchmark) | 13.14 | 14.99 | 11.46 | 432.3 |
| tuned | 10.81 | 15.68 | 11.16 | 328.3 |

Validation RMSE changed from 13.14 to 10.81 (2.33 cycles lower). This is a single-seed measurement.
