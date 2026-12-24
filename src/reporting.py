"""Build numerical audit tables and figures from a completed benchmark."""

import numpy as np
import pandas as pd
from src.ablation import VARIANTS
from src.explainability import validate_windows, temporal
from src.metrics import OUT, NAMES, weights, summarize, cost_report
from src import plotting


def report(X, cfg):
    frame = pd.read_csv(OUT / "predictions.csv", float_precision="round_trip")
    ab = pd.read_csv(OUT / "ablation_predictions.csv", float_precision="round_trip")
    np.testing.assert_array_equal(frame[["row", "y", "fold"]], ab[["row", "y", "fold"]])
    y = frame.y.to_numpy()
    w = weights(y, cfg["cv"]["bootstrap_n"], cfg["random_seed"])
    bands, draws = summarize(frame, NAMES, w, "models")
    _, variants = summarize(ab, list(VARIANTS), w, "ablation")
    pairs = []
    for samples, ref in [(draws, "MLP"), (variants, "Reference")]:
        for name, sample in samples.items():
            if name != ref:
                delta = sample - samples[ref]
                lo, hi = np.percentile(delta, [2.5, 97.5])
                pairs.append(dict(model=name, reference=ref, lower=lo, upper=hi))
    pd.DataFrame(pairs).to_csv(OUT / "paired_AP.csv", index=False)
    cost_report(frame, cfg, w)
    validate_windows(X, y, cfg)
    temporal(X, y, cfg)
    plotting.overview(X, frame)
    plotting.discrimination(frame, bands)
    plotting.policies(frame)
    plotting.explanations(X, frame)
    print(pd.read_csv(OUT / "models.csv").query("metric=='AP'"))
    print(pd.read_csv(OUT / "costs.csv").to_string(index=False))
