"""Stratified, paired bootstrap of held-out rows conditional on fitted predictors."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from src.evaluation import MODELS, OUT

NAMES = MODELS + ["Stack", "Platt"]
METRICS = ["AP", "AUROC", "Brier", "Precision", "Recall", "F1"]


def weights(y, n, seed):
    rng = np.random.default_rng(seed)
    w = np.zeros((n, len(y)), dtype=np.int16)
    for c in (0, 1):
        idx = np.flatnonzero(y == c)
        w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=n)
    return w


def score(y, p):
    flag = p >= 0.5
    tp = y[flag].sum()
    return [
        average_precision_score(y, p),
        roc_auc_score(y, p),
        brier_score_loss(y, p),
        tp / max(1, flag.sum()),
        tp / y.sum(),
        2 * tp / (flag.sum() + y.sum()),
    ]


def bootstrap(y, p, w, curves=False):
    """Group ties before integrating non-interpolated AP and trapezoidal ROC."""
    order = np.argsort(-p)
    ends = np.flatnonzero(np.r_[np.diff(p[order]) != 0, True])
    metrics, roc, pr = [], [], []
    grid = np.linspace(0, 1, 101)
    for block in np.array_split(w, 10):
        counts = block[:, order]
        hits = (counts * y[order]).cumsum(axis=1)[:, ends]
        total = counts.cumsum(axis=1)[:, ends]
        tpr = hits / y.sum()
        fpr = (total - hits) / (len(y) - y.sum())
        prec = np.divide(hits, total, out=np.ones_like(tpr), where=total > 0)
        ap = (np.diff(tpr, axis=1, prepend=0) * prec).sum(1)
        auc = (
            np.diff(fpr, axis=1, prepend=0)
            * (tpr + np.c_[np.zeros(len(block)), tpr[:, :-1]])
            / 2
        ).sum(1)
        brier = (block * (p - y) ** 2).mean(1)
        flag = p >= 0.5
        tp = (block * (flag * y)).sum(1)
        alerts = block[:, flag].sum(1)
        metrics.append(
            np.column_stack(
                [
                    ap,
                    auc,
                    brier,
                    tp / np.maximum(1, alerts),
                    tp / y.sum(),
                    2 * tp / (alerts + y.sum()),
                ]
            )
        )
        if curves:
            for f, t, r in zip(fpr, tpr, prec):
                roc.append(np.interp(grid, np.r_[0, f], np.r_[0, t]))
                pr.append(r[np.searchsorted(t, grid)])
    return np.vstack(metrics), np.asarray(roc), np.asarray(pr)


def stats(values, samples, pooled):
    lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
    return dict(
        mean=np.mean(values),
        sd=np.std(values, ddof=1),
        pooled=pooled,
        lower=lo,
        upper=hi,
    )


def summarize(frame, names, w, prefix):
    rows, folds, bands, samples = [], [], {}, {}
    y = frame.y.to_numpy()
    for name in names:
        p = frame[name].to_numpy()
        values = []
        for k, f in frame.groupby("fold"):
            vals = score(f.y.to_numpy(), f[name].to_numpy())
            values.append(vals)
            folds.append(dict(name=name, fold=k, **dict(zip(METRICS, vals))))
        boot, roc, pr = bootstrap(y, p, w, prefix == "models")
        samples[name] = boot[:, 0]
        if len(roc):
            bands[name] = np.percentile([roc, pr], [2.5, 97.5], axis=1)
        for j, (metric, point) in enumerate(zip(METRICS, score(y, p))):
            rows.append(
                dict(
                    name=name,
                    metric=metric,
                    **stats(np.array(values)[:, j], boot[:, j], point),
                )
            )
    pd.DataFrame(folds).to_csv(OUT / f"{prefix}_folds.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / f"{prefix}.csv", index=False)
    return bands, samples


def cost_report(frame, cfg, w):
    rows, per_fold = [], []
    y = frame.y.to_numpy()
    p = frame.Platt.to_numpy()
    for ratio in cfg["ratios"]:
        baseline = ratio * y * (p < 0.5) + (1 - y) * (p >= 0.5)
        for rule, threshold in [
            ("Default", 0.5),
            ("Bayes", 1 / (ratio + 1)),
            ("Inner PR", frame[f"tau{ratio}"].to_numpy()),
        ]:
            alerts = p >= threshold
            fn = y * (~alerts)
            fp = (1 - y) * alerts
            costs = ratio * fn + fp
            gain = baseline - costs
            avg = lambda a: (w * a).mean(1)
            for k, idx in frame.groupby("fold").groups.items():
                per_fold.append(
                    dict(
                        ratio=ratio,
                        rule=rule,
                        fold=k,
                        threshold=np.broadcast_to(threshold, y.shape)[idx[0]],
                        cost=costs[idx].mean(),
                        FN=fn[idx].sum(),
                        FP=fp[idx].sum(),
                    )
                )
            folds = pd.DataFrame(per_fold).tail(frame.fold.nunique())
            rows.append(
                dict(
                    ratio=ratio,
                    rule=rule,
                    FN=fn.sum(),
                    FP=fp.sum(),
                    TP=y.sum() - fn.sum(),
                    inspections=alerts.sum(),
                    **stats(folds.cost, avg(costs), costs.mean()),
                    savings_pct=100 * gain.sum() / baseline.sum(),
                    savings_low=100 * np.percentile(avg(gain) / avg(baseline), 2.5),
                    savings_high=100 * np.percentile(avg(gain) / avg(baseline), 97.5),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "costs.csv", index=False)
    pd.DataFrame(per_fold).to_csv(OUT / "cost_folds.csv", index=False)
