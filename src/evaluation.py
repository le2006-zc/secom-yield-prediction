"""Nested Stratified K-Fold CV benchmark, Optuna tuning, probability calibration, and cost-sensitive optimization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.models import TorchFocalMLPClassifier
from src.preprocessing import build_preprocessing_steps

optuna.logging.set_verbosity(optuna.logging.WARNING)

OUT = Path("results")
MODELS = ["L1", "L2", "XGB", "LGB", "Cat", "MLP"]
STACK_MODELS = ["L2", "XGB", "LGB", "Cat"]
BASE: Dict[str, Dict[str, Any]] = {
    "L1": {"C": 0.1},
    "L2": {"C": 0.01},
    "XGB": dict(
        n_estimators=100, max_depth=3, learning_rate=0.06, colsample_bytree=0.7
    ),
    "LGB": dict(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        num_leaves=12,
        colsample_bytree=0.7,
    ),
    "Cat": dict(iterations=120, depth=4, learning_rate=0.06),
    "MLP": dict(width=64, dropout=0.35, lr=1e-3, gamma=2.0, epochs=24, alpha=0.8),
}


def splits(y: np.ndarray, n_splits: int, seed: int):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y))


def prepare(
    train: pd.DataFrame,
    y_train: np.ndarray,
    valid: pd.DataFrame,
    cfg: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, list[str]]:
    steps = build_preprocessing_steps(
        imputer_name="median",
        selector_name="none",
        sampler_name="class_weight",
        use_cleaning=True,
        config=cfg,
    )
    x_tr = train
    x_va = valid
    for step_name, step in steps:
        if step_name != "sampler":
            x_tr = step.fit_transform(x_tr, y_train)
            x_va = step.transform(x_va)
    names = list(train.columns)
    for step_name, step in steps:
        if hasattr(step, "get_feature_names_out"):
            names = list(step.get_feature_names_out(names))
    return np.asarray(x_tr, dtype=np.float64), np.asarray(x_va, dtype=np.float64), names


def _build_clf(name: str, y_train: np.ndarray, params: Dict[str, Any], seed: int):
    n_neg = int((y_train == 0).sum())
    n_pos = max(int((y_train == 1).sum()), 1)
    weight = n_neg / n_pos
    if name == "L1":
        return LogisticRegression(
            penalty="l1",
            solver="liblinear",
            C=params["C"],
            class_weight="balanced",
            max_iter=1500,
            random_state=seed,
        )
    if name == "L2":
        return LogisticRegression(
            penalty="l2",
            solver="lbfgs",
            C=params["C"],
            class_weight="balanced",
            max_iter=1500,
            random_state=seed,
        )
    if name == "XGB":
        return XGBClassifier(
            **params,
            scale_pos_weight=weight,
            tree_method="hist",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        )
    if name == "LGB":
        return LGBMClassifier(
            **params,
            class_weight="balanced",
            force_col_wise=True,
            verbose=-1,
            random_state=seed,
            n_jobs=1,
        )
    if name == "Cat":
        return CatBoostClassifier(
            **params,
            auto_class_weights="Balanced",
            verbose=0,
            random_seed=seed,
            thread_count=1,
        )
    if name == "MLP":
        return TorchFocalMLPClassifier(
            hidden_dim=int(params.get("width", params.get("hidden_dim", 64))),
            dropout=float(params.get("dropout", 0.35)),
            lr=float(params.get("lr", 1e-3)),
            focal_gamma=float(params.get("gamma", params.get("focal_gamma", 2.0))),
            focal_alpha=float(params.get("alpha", params.get("focal_alpha", 0.8))),
            epochs=int(params.get("epochs", 24)),
            random_state=seed,
        )
    raise ValueError(f"Unknown model {name}")


def predict(
    name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    params: Dict[str, Any],
    seed: int,
    explain: bool = False,
):
    clf = _build_clf(name, y_train, params, seed)
    clf.fit(x_train, y_train)
    if explain:
        return clf
    return clf.predict_proba(x_valid)[:, 1]


def suggest_params(trial: optuna.Trial, model_name: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Sample hyperparameters for a given model within its Optuna search space."""
    if model_name == "L1":
        return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}
    if model_name == "L2":
        return {"C": trial.suggest_float("C", 1e-4, 10.0, log=True)}
    if model_name == "XGB":
        return {
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "n_estimators": trial.suggest_int("n_estimators", 60, 220),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 20.0, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        }
    if model_name == "LGB":
        return {
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "n_estimators": trial.suggest_int("n_estimators", 60, 220),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 20.0, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        }
    if model_name == "Cat":
        return {
            "depth": trial.suggest_int("depth", 3, 6),
            "iterations": trial.suggest_int("iterations", 80, 250),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
        }
    if model_name == "MLP":
        mlp_cfg = cfg.get("mlp", {})
        return {
            "width": trial.suggest_categorical("width", [32, 64, 96]),
            "lr": trial.suggest_float("lr", 5e-4, 5e-3, log=True),
            "dropout": trial.suggest_float("dropout", 0.15, 0.45),
            "gamma": trial.suggest_float("gamma", 1.0, 3.0),
            "epochs": int(mlp_cfg.get("epochs", 24)),
            "alpha": float(mlp_cfg.get("alpha", 0.8)),
        }
    raise ValueError(f"Unknown model {model_name}")


def tune(
    model_name: str,
    train: pd.DataFrame,
    target: np.ndarray,
    cfg: Dict[str, Any],
    seed: int,
    fold_id: int = 0,
    cached_inner: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run Optuna TPE inner-CV hyperparameter search without outer leakage."""
    inner_splits = int(cfg["cv"]["inner_splits"])
    n_trials = int(cfg.get("trials", 12))

    if cached_inner is None:
        cached_inner = []
        for tr_idx, va_idx in splits(target, inner_splits, seed):
            x_tr, x_va, _ = prepare(train.iloc[tr_idx], target[tr_idx], train.iloc[va_idx], cfg)
            cached_inner.append((x_tr, target[tr_idx], x_va, target[va_idx]))

    trial_records: List[Dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, model_name, cfg)
        inner_ap: List[float] = []
        for x_tr, y_tr_in, x_va, y_va_in in cached_inner:
            p_va = predict(model_name, x_tr, y_tr_in, x_va, params, seed)
            inner_ap.append(float(average_precision_score(y_va_in, p_va)))
        mean_ap = float(np.mean(inner_ap))
        trial_records.append(
            {
                "trial": int(trial.number),
                "mean_AP": mean_ap,
                "params": dict(params),
                "inner_AP": inner_ap,
            }
        )
        return mean_ap

    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=4)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_trial = max(trial_records, key=lambda t: t["mean_AP"])
    best_params = dict(best_trial["params"])
    record = {
        "fold": int(fold_id),
        "model": model_name,
        "best": best_params,
        "trials": trial_records,
    }
    return best_params, record


def find_optimal_threshold(y: np.ndarray, p: np.ndarray, ratio: float) -> Tuple[float, pd.DataFrame]:
    """Minimize expected cost (FN * ratio + FP) / N across all unique probability cutoffs."""
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(p, dtype=np.float64)
    grid = np.unique(np.r_[p_arr, 1.0])
    costs = [float(np.mean(ratio * y_arr * (p_arr < t) + (1.0 - y_arr) * (p_arr >= t))) for t in grid]
    df = pd.DataFrame({"threshold": grid, "cost": costs})
    tau = float(df.loc[df["cost"] == df["cost"].min(), "threshold"].max())
    return tau, df


def meta_logits(
    x: pd.DataFrame,
    target: np.ndarray,
    test: pd.DataFrame,
    cfg: Dict[str, Any],
    seed: int,
) -> np.ndarray:
    inner_splits = int(cfg["cv"]["inner_splits"])
    oof = np.zeros((len(x), len(STACK_MODELS)), dtype=np.float64)
    test_feats = np.zeros((len(test), len(STACK_MODELS)), dtype=np.float64)

    for tr_idx, va_idx in splits(target, inner_splits, seed):
        x_tr, x_va, _ = prepare(x.iloc[tr_idx], target[tr_idx], x.iloc[va_idx], cfg)
        for j, m in enumerate(STACK_MODELS):
            oof[va_idx, j] = predict(m, x_tr, target[tr_idx], x_va, BASE[m], seed)

    x_full, x_te, _ = prepare(x, target, test, cfg)
    for j, m in enumerate(STACK_MODELS):
        test_feats[:, j] = predict(m, x_full, target, x_te, BASE[m], seed)

    meta = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=seed)
    meta.fit(oof, target)
    return meta.decision_function(test_feats)


def fit_stack(
    train: pd.DataFrame,
    y: np.ndarray,
    valid: pd.DataFrame,
    cfg: Dict[str, Any],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    inner_splits = int(cfg["cv"]["inner_splits"])
    raw_logits = meta_logits(train, y, valid, cfg, seed)
    raw_probs = expit(raw_logits)

    oof_logits = np.zeros(len(train), dtype=np.float64)
    for tr_idx, va_idx in splits(y, inner_splits, seed):
        oof_logits[va_idx] = meta_logits(
            train.iloc[tr_idx], y[tr_idx], train.iloc[va_idx], cfg, seed
        )

    platt = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    platt.fit(oof_logits.reshape(-1, 1), y)
    calibrated = platt.predict_proba(raw_logits.reshape(-1, 1))[:, 1]
    return raw_probs, calibrated


def policy_scores(
    train: pd.DataFrame,
    y: np.ndarray,
    cfg: Dict[str, Any],
    seed: int,
) -> np.ndarray:
    inner_splits = int(cfg["cv"]["inner_splits"])
    oof = np.zeros(len(train), dtype=np.float64)
    for tr_idx, va_idx in splits(y, inner_splits, seed):
        _, cal = fit_stack(train.iloc[tr_idx], y[tr_idx], train.iloc[va_idx], cfg, seed)
        oof[va_idx] = cal
    return oof


def benchmark(X: pd.DataFrame, y: np.ndarray, cfg: Dict[str, Any]) -> None:
    """Full Nested 5x3 CV benchmark with Optuna TPE tuning, Stacking, Calibration, and Policy Search."""
    from concurrent.futures import ProcessPoolExecutor

    folds = splits(y, cfg["cv"]["outer_splits"], cfg["random_seed"])
    with ProcessPoolExecutor(max_workers=cfg.get("workers", 1)) as pool:
        jobs = [pool.submit(run_fold, X, y, cfg, k, a, b) for k, (a, b) in enumerate(folds)]
        results = [job.result() for job in jobs]
    frames, histories, curves, attributions, logs = zip(*results)
    oof = pd.concat(frames).sort_index()
    (OUT / "tuning.json").write_text(json.dumps(sum(histories, []), indent=2))
    oof.to_csv(OUT / "predictions.csv", index=False)
    pd.concat(sum(attributions, [])).sort_index().to_csv(OUT / "shap.csv", index_label="row")
    pd.concat(sum(curves, [])).to_csv(OUT / "policy_search.csv", index=False)
    pd.DataFrame(sum(logs, [])).to_csv(OUT / "splits.csv", index=False)


def run_fold(X, y, cfg, k, tr, te):
    seed = cfg["random_seed"]
    train = X.iloc[tr]
    target = y[tr]
    x, v, names = prepare(train, target, X.iloc[te], cfg)
    oof = pd.DataFrame({"row": te, "y": y[te], "fold": k}, index=te)
    history, curves, attributions, audit = [], [], [], []
    for row_id in tr:
        audit.append({"fold": k, "row": int(row_id), "inner": int(cfg["cv"]["inner_splits"])})

    inner_splits = int(cfg["cv"]["inner_splits"])
    cached_inner: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for tr_in, va_in in splits(target, inner_splits, seed + k):
        x_tr_in, x_va_in, _ = prepare(train.iloc[tr_in], target[tr_in], train.iloc[va_in], cfg)
        cached_inner.append((x_tr_in, target[tr_in], x_va_in, target[va_in]))

    for m in MODELS:
        params, record = tune(m, train, target, cfg, seed + k, fold_id=k, cached_inner=cached_inner)
        history.append(record)
        if m == "XGB":
            model = predict(m, x, target, v, params, seed + k, explain=True)
            oof.loc[te, m] = model.predict_proba(v)[:, 1]
            matrix = xgb.DMatrix(v, nthread=1)
            phi = model.get_booster().predict(matrix, pred_contribs=True)
            attributions.append(pd.DataFrame(phi, index=te, columns=names + ["bias"]))
        else:
            oof.loc[te, m] = predict(m, x, target, v, params, seed + k)

    p = policy_scores(train, target, cfg, seed)
    policy_by_row = dict(zip(tr, p))
    for entry in audit:
        entry["policy_score"] = policy_by_row[entry["row"]]
    raw, cal = fit_stack(train, target, X.iloc[te], cfg, seed)
    oof.loc[te, "Stack"] = raw
    oof.loc[te, "Platt"] = cal
    for ratio in cfg["ratios"]:
        threshold, curve = find_optimal_threshold(target, p, ratio)
        curves.append(curve.assign(fold=k, ratio=ratio, chosen=threshold))
        oof.loc[te, f"tau{ratio}"] = threshold
    return oof, history, curves, attributions, audit
