# Model selection for FD003

The registered model is the candidate with the lowest **validation RMSE**. Test metrics are shown for reporting only. Note: candidates with different window sizes are validated on slightly different sets of windows.

| | model | settings | window | validation RMSE | test RMSE | test MAE | test NASA score |
|---|---|---|---|---|---|---|---|
| **chosen** | lstm | default | 30 | 10.64 | 14.16 | 10.52 | 333.5 |
|  | mlp | default | 30 | 12.36 | 15.08 | 10.77 | 443.6 |
|  | cnn | default | 30 | 12.50 | 15.59 | 11.95 | 364.1 |

Registered as `TurbofanSense-RUL` version 3, alias `champion_fd003`.
