# Model selection for FD002

The registered model is the candidate with the lowest **validation RMSE**. Test metrics are shown for reporting only. Note: candidates with different window sizes are validated on slightly different sets of windows.

| | model | settings | window | validation RMSE | test RMSE | test MAE | test NASA score |
|---|---|---|---|---|---|---|---|
| **chosen** | lstm | default | 30 | 15.26 | 27.47 | 17.93 | 9,045.4 |
|  | mlp | default | 30 | 15.92 | 27.74 | 18.38 | 10,273.1 |
|  | cnn | default | 30 | 17.07 | 28.50 | 19.81 | 12,036.0 |

Registered as `TurbofanSense-RUL` version 2, alias `champion_fd002`.
