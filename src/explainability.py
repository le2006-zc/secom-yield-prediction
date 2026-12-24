"""Exploratory risk windows and a separate forward-in-time stress test."""

import numpy as np
import pandas as pd
import xgboost as xgb
from src.evaluation import OUT, BASE, prepare, predict, splits
from src.metrics import score, METRICS, weights, bootstrap


def validate_windows(X, y, cfg):
    """Select the sensor and riskier tail on train only, then count held-out events."""
    rows = []
    seed = cfg["random_seed"]
    for k, (a, b) in enumerate(splits(y, cfg["cv"]["outer_splits"], seed)):
        train = X.iloc[a]
        x, v, names = prepare(train, y[a], X.iloc[b], cfg)
        model = predict("XGB", x, y[a], v, BASE["XGB"], seed, explain=True)
        phi = model.get_booster().predict(
            xgb.DMatrix(x, nthread=1), pred_contribs=True
        )[:, :-1]
        for j in np.argsort(np.abs(phi).mean(0))[::-1][:3]:
            name = names[j]
            raw = train[name].to_numpy()
            low, high = np.nanquantile(raw, [0.1, 0.9])
            lower, upper = raw <= low, raw >= high
            use_high = phi[upper, j].mean() > phi[lower, j].mean()
            z = X.iloc[b][name].to_numpy()
            flag = z >= high if use_high else z <= low
            rest = np.isfinite(z) & ~flag
            rows.append(
                dict(
                    fold=k,
                    sensor=name,
                    direction="high" if use_high else "low",
                    p10=low,
                    p90=high,
                    flagged=flag.sum(),
                    events=y[b][flag].sum(),
                    others=rest.sum(),
                    other_events=y[b][rest].sum(),
                    missing=np.isnan(z).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "window_audit.csv", index=False)


def temporal(X, y, cfg):
    from src.data_loader import load_secom_data

    _, _, times = load_secom_data()
    assert times.notna().all()
    cutoff = times.sort_values().iloc[int(0.8 * len(X))]
    a = np.flatnonzero(times < cutoff)
    b = np.flatnonzero(times >= cutoff)
    assert times.iloc[a].max() < times.iloc[b].min()
    x, v, _ = prepare(X.iloc[a], y[a], X.iloc[b], cfg)
    seed = cfg["random_seed"]
    w = weights(y[b], cfg["cv"]["bootstrap_n"], seed)
    out = pd.DataFrame(dict(row=b, y=y[b], time=times.iloc[b].to_numpy()))
    rows = []
    for name, params in BASE.items():
        p = predict(name, x, y[a], v, params, seed)
        out[name] = p
        draws, _, _ = bootstrap(y[b], p, w)
        for j, val in enumerate(score(y[b], p)):
            lo, hi = np.percentile(draws[:, j], [2.5, 97.5])
            rows.append(
                dict(
                    model=name,
                    metric=METRICS[j],
                    estimate=val,
                    lower=lo,
                    upper=hi,
                    cutoff=cutoff,
                    n_test=len(b),
                    failures=y[b].sum(),
                )
            )
    out.to_csv(OUT / "future_predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "future.csv", index=False)
