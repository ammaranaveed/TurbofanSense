"""Environment verification script for TurbofanSense.

Run from the project root:
    python scripts/check_env.py
"""
import os
import platform
import sys
from importlib.metadata import PackageNotFoundError, version

PACKAGES = [
    "torch", "mlflow", "optuna", "numpy", "pandas", "scikit-learn",
    "matplotlib", "seaborn", "PyYAML", "joblib", "pytest",
]


def main() -> int:
    """Print environment details and return 0 if everything is installed."""
    print("=" * 55)
    print("TurbofanSense - Environment Check")
    print("=" * 55)
    print(f"Python version  : {sys.version.split()[0]}")
    print(f"Python location : {sys.executable}")
    print(f"Operating system: {platform.system()} {platform.release()}")
    print(f"CPU             : {platform.processor()}")
    print(f"CPU cores       : {os.cpu_count()}")
    print("-" * 55)

    missing = []
    for package in PACKAGES:
        try:
            print(f"{package:<14}: {version(package)}")
        except PackageNotFoundError:
            print(f"{package:<14}: NOT INSTALLED")
            missing.append(package)

    if missing:
        print(f"\nMissing packages: {missing}")
        return 1

    # Imported only after we know torch and numpy exist.
    import numpy as np
    import torch

    print("-" * 55)
    print(f"CUDA available  : {torch.cuda.is_available()}")
    print("Device used     : cpu (this project always trains on CPU)")
    print(f"Torch threads   : {torch.get_num_threads()}")

    # Tiny test: numpy <-> torch bridge must work.
    tensor = torch.from_numpy(np.ones((2, 3), dtype="float32"))
    print(f"Tensor test     : shape={tuple(tensor.shape)}, dtype={tensor.dtype}")
    print("=" * 55)
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())