"""Run from the repository root."""

import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"

import yaml
import torch
from src.data_loader import load_secom_data
from src.evaluation import benchmark


def main():
    torch.set_num_threads(1)
    cfg = yaml.safe_load(open("config.yaml"))
    X, y, _ = load_secom_data()
    print(X.shape, y.sum(), X.isna().mean().mean(), flush=True)
    os.makedirs("results", exist_ok=True)
    benchmark(X, y.to_numpy(), cfg)
    from src.ablation import ablate

    ablate(X, y.to_numpy(), cfg)
    from src.reporting import report

    report(X, cfg)


if __name__ == "__main__":
    main()
