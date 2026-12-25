# Model selection for FD004

The registered model is the candidate with the lowest **validation RMSE**. Test metrics are shown for reporting only. Note: candidates with different window sizes are validated on slightly different sets of windows.

| | model | settings | window | validation RMSE | test RMSE | test MAE | test NASA score |
|---|---|---|---|---|---|---|---|
| **chosen** | lstm | default | 30 | 15.80 | 27.04 | 19.30 | 6,111.2 |
|  | mlp | default | 30 | 15.88 | 27.71 | 19.56 | 5,749.4 |
|  | cnn | default | 30 | 18.38 | 26.92 | 19.62 | 4,895.0 |

Registered as `TurbofanSense-RUL` version 4, alias `champion_fd004`.
