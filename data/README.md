# Data folder

The NASA C-MAPSS dataset is **not** stored in this repository.

1. Download `CMAPSSData.zip` from the NASA Prognostics Data Repository:
   https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
2. Place the ZIP inside `data/raw/` and extract it there.
3. You should now have 12 files in `data/raw/`:
   `train_FD00X.txt`, `test_FD00X.txt`, `RUL_FD00X.txt` for X = 1..4.
4. Run `python scripts/inspect_data.py` to verify them.

`data/processed/` is created by `python scripts/prepare_data.py`.