"""Data loading and validation utilities for the UCI SECOM dataset."""

from __future__ import annotations


import urllib.request
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


import hashlib
import io
import zipfile

URL = "https://archive.ics.uci.edu/static/public/179/secom.zip"
DIGESTS = {
    "secom.data": "20f0e7ee434f7dcbae0eea9ffff009a2b57f42d6b0dc9a5bd4f00782c0a3374c",
    "secom_labels.data": "126884cf453705c9e61a903fe906f0665a3b45ce3639e621edc5c93c89627e03",
}


def download_secom_if_missing(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    files = [data_dir / name for name in DIGESTS]
    if not all(f.exists() for f in files):
        with urllib.request.urlopen(URL, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        for file in files:
            if not file.exists():
                content = archive.read(file.name)
                if hashlib.sha256(content).hexdigest() != DIGESTS[file.name]:
                    raise ValueError(f"Unexpected UCI content for {file}")
                file.write_bytes(content)
    for file in files:
        if hashlib.sha256(file.read_bytes()).hexdigest() != DIGESTS[file.name]:
            raise ValueError(f"Checksum mismatch for {file}")
    return files


def load_secom_data(
    data_dir: str | Path = "data/raw",
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load UCI SECOM sensor matrix, binary yield labels, and wafer timestamps.

    Label encoding:
        Original -1 (Pass) -> 0
        Original  1 (Fail) -> 1

    Returns:
        X: DataFrame of shape (1567, 590) with columns Sensor_0 .. Sensor_589.
        y: Series of shape (1567,) with binary int labels (0=Pass, 1=Fail).
        timestamps: Series of parsed datetime timestamps.
    """
    data_path, labels_path = download_secom_if_missing(Path(data_dir))

    X = pd.read_csv(data_path, sep=r"\s+", header=None, na_values=["NaN", "nan", "NA"])
    X.columns = [f"Sensor_{i}" for i in range(X.shape[1])]
    X = X.astype(np.float64)

    labels_df = pd.read_csv(
        labels_path,
        sep=r"\s+",
        header=None,
        names=["raw_label", "timestamp"],
        quotechar='"',
    )
    y = (labels_df["raw_label"] == 1).astype(np.int64)
    y.name = "wafer_fail"

    timestamps = pd.to_datetime(
        labels_df["timestamp"], format="%d/%m/%Y %H:%M:%S", errors="coerce"
    )
    timestamps.name = "timestamp"

    if len(X) != len(y):
        raise ValueError(
            f"Row mismatch between features ({len(X)}) and labels ({len(y)})."
        )

    return X, y, timestamps
