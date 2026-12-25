# Model selection for FD001

The registered model is the candidate with the lowest **validation RMSE**. Test metrics are shown for reporting only. Note: candidates with different window sizes are validated on slightly different sets of windows.

| | model | settings | window | validation RMSE | test RMSE | test MAE | test NASA score |
|---|---|---|---|---|---|---|---|
| **chosen** | lstm | tuned | 50 | 10.81 | 15.68 | 11.16 | 328.3 |
|  | lstm | default | 30 | 13.14 | 14.99 | 11.46 | 432.3 |
|  | mlp | default | 30 | 13.83 | 15.70 | 12.05 | 396.0 |
|  | cnn | default | 30 | 14.58 | 15.75 | 12.28 | 359.7 |

Registered as `TurbofanSense-RUL` version 1, alias `champion_fd001`.
