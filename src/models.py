"""Model definitions, Optuna tuning, PyTorch Focal-Loss ResMLP, and Calibrated Stacking."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import optuna
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from src.preprocessing import build_preprocessing_steps

try:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

optuna.logging.set_verbosity(optuna.logging.WARNING)


class FocalLoss(nn.Module):
    """Binary Focal Loss for extreme class imbalance."""

    def __init__(self, alpha: float = 0.80, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        focal_weight = alpha_t * torch.pow(1.0 - pt, self.gamma)
        return torch.mean(focal_weight * bce_loss)


class ResidualBlock(nn.Module):
    """Tabular residual block with LayerNorm, SiLU, and Dropout."""

    def __init__(self, dim: int, dropout: float = 0.35) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class TabularResMLP(nn.Module):
    """Residual MLP with LayerNorm designed for small-sample tabular sensor data."""

    def __init__(self, in_features: int, hidden_dim: int = 64, dropout: float = 0.35) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.res1 = ResidualBlock(hidden_dim, dropout=dropout)
        self.res2 = ResidualBlock(hidden_dim, dropout=dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h).squeeze(-1)


class TorchFocalMLPClassifier(BaseEstimator, ClassifierMixin):
    """Scikit-learn compatible PyTorch Residual MLP trained with Focal Loss and early stopping."""

    def __init__(
        self,
        hidden_dim: int = 64,
        dropout: float = 0.35,
        focal_alpha: float = 0.80,
        focal_gamma: float = 2.0,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        epochs: int = 60,
        patience: int = 10,
        batch_size: int = 64,
        random_state: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.patience = patience
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchFocalMLPClassifier":
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        self.classes_ = np.array([0, 1])

        # Internal stratified validation split for early stopping (no outer leakage)
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_arr, y_arr, test_size=0.15, stratify=y_arr, random_state=self.random_state
        )

        # Clip extreme scaled values for neural net stability
        X_tr = np.clip(X_tr, -10.0, 10.0)
        X_val = np.clip(X_val, -10.0, 10.0)

        X_tr_t = torch.from_numpy(X_tr)
        y_tr_t = torch.from_numpy(y_tr)
        X_val_t = torch.from_numpy(X_val)

        self.model_ = TabularResMLP(
            in_features=X_arr.shape[1],
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        )
        criterion = FocalLoss(alpha=self.focal_alpha, gamma=self.focal_gamma)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        best_val_ap = -1.0
        best_state = deepcopy(self.model_.state_dict())
        patience_counter = 0
        n_train = len(X_tr_t)

        for _ in range(self.epochs):
            self.model_.train()
            perm = torch.randperm(n_train)
            for start in range(0, n_train, self.batch_size):
                idx = perm[start : start + self.batch_size]
                optimizer.zero_grad()
                logits = self.model_(X_tr_t[idx])
                loss = criterion(logits, y_tr_t[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()

            self.model_.eval()
            with torch.no_grad():
                val_probs = torch.sigmoid(self.model_(X_val_t)).numpy()
            val_ap = average_precision_score(y_val, val_probs) if y_val.sum() > 0 else 0.0

            if val_ap > best_val_ap + 1e-4:
                best_val_ap = val_ap
                best_state = deepcopy(self.model_.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break

        self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.clip(np.asarray(X, dtype=np.float32), -10.0, 10.0)
        self.model_.eval()
        with torch.no_grad():
            probs = torch.sigmoid(self.model_(torch.from_numpy(X_arr))).numpy()
        probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
        return np.column_stack([1.0 - probs, probs])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)


def _instantiate_model(model_name: str, params: Dict[str, Any], seed: int, scale_pos_weight: float) -> Any:
    if model_name == "logreg":
        return LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            C=params["C"],
            l1_ratio=params["l1_ratio"],
            class_weight="balanced",
            tol=1e-3,
            max_iter=1500,
            random_state=seed,
        )
    if model_name == "xgboost":
        return XGBClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"],
            reg_lambda=params["reg_lambda"],
            reg_alpha=params["reg_alpha"],
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        )
    if model_name == "lightgbm":
        return LGBMClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            num_leaves=params["num_leaves"],
            learning_rate=params["learning_rate"],
            subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"],
            min_child_samples=params["min_child_samples"],
            reg_lambda=params["reg_lambda"],
            class_weight="balanced",
            force_col_wise=True,
            verbose=-1,
            random_state=seed,
            n_jobs=1,
        )
    if model_name == "catboost":
        return CatBoostClassifier(
            iterations=params["iterations"],
            depth=params["depth"],
            learning_rate=params["learning_rate"],
            l2_leaf_reg=params["l2_leaf_reg"],
            auto_class_weights="Balanced",
            verbose=0,
            random_seed=seed,
            thread_count=1,
        )
    if model_name == "mlp":
        return TorchFocalMLPClassifier(
            hidden_dim=params["hidden_dim"],
            dropout=params["dropout"],
            focal_alpha=params["focal_alpha"],
            focal_gamma=params["focal_gamma"],
            lr=params["lr"],
            weight_decay=params["weight_decay"],
            epochs=params["epochs"],
            patience=params["patience"],
            batch_size=params["batch_size"],
            random_state=seed,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def _suggest_params(trial: optuna.Trial, model_name: str, config: Dict[str, Any]) -> Dict[str, Any]:
    if model_name == "logreg":
        return {
            "C": trial.suggest_float("C", 1e-3, 10.0, log=True),
            "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
        }
    if model_name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 300),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
        }
    if model_name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 300),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "num_leaves": trial.suggest_int("num_leaves", 7, 31),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 35),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }
    if model_name == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 100, 350),
            "depth": trial.suggest_int("depth", 3, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
        }
    if model_name == "mlp":
        mlp_cfg = config.get("mlp", {})
        return {
            "hidden_dim": trial.suggest_categorical("hidden_dim", [48, 64, 96]),
            "dropout": trial.suggest_float("dropout", 0.20, 0.50),
            "focal_alpha": float(mlp_cfg.get("focal_alpha", 0.80)),
            "focal_gamma": trial.suggest_float("focal_gamma", 1.5, 2.5),
            "lr": trial.suggest_float("lr", 5e-4, 3e-3, log=True),
            "weight_decay": float(mlp_cfg.get("weight_decay", 1e-2)),
            "epochs": int(mlp_cfg.get("epochs", 60)),
            "patience": int(mlp_cfg.get("patience", 10)),
            "batch_size": int(mlp_cfg.get("batch_size", 64)),
        }
    raise ValueError(f"Unknown model_name: {model_name}")


def prepare_inner_cv_folds(
    X_train: Any,
    y_train: np.ndarray,
    preproc_cfg: Dict[str, str],
    config: Dict[str, Any],
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute strictly anti-leakage inner-CV transformed arrays for fast Optuna/Stacking."""
    seed = int(config.get("random_seed", 42))
    inner_splits = int(config["cv"]["inner_splits"])
    inner_cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)

    cached: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for tr_idx, val_idx in inner_cv.split(X_train, y_train):
        X_tr_in = X_train.iloc[tr_idx] if hasattr(X_train, "iloc") else X_train[tr_idx]
        X_val_in = X_train.iloc[val_idx] if hasattr(X_train, "iloc") else X_train[val_idx]
        y_tr_in, y_val_in = y_train[tr_idx], y_train[val_idx]

        steps = build_preprocessing_steps(
            imputer_name=preproc_cfg["imputer"],
            selector_name=preproc_cfg["selector"],
            sampler_name=preproc_cfg["sampler"],
            use_cleaning=True,
            config=config,
        )
        # Fit transformers on X_tr_in only, resample X_tr_in only, transform X_val_in without resampling
        X_tr_curr, y_tr_curr = X_tr_in, y_tr_in
        X_val_curr = X_val_in
        for step_name, step in steps:
            if step_name == "sampler":
                X_tr_curr, y_tr_curr = step.fit_resample(X_tr_curr, y_tr_curr)
            else:
                X_tr_curr = step.fit_transform(X_tr_curr, y_tr_curr)
                X_val_curr = step.transform(X_val_curr)

        cached.append((np.asarray(X_tr_curr), np.asarray(y_tr_curr), np.asarray(X_val_curr), y_val_in, val_idx))
    return cached


def tune_model_inner_cv(
    model_name: str,
    X_train: Any,
    y_train: np.ndarray,
    preproc_cfg: Dict[str, Any],
    config: Dict[str, Any],
    n_trials: Optional[int] = None,
    cached_inner_folds: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> Tuple[Dict[str, Any], float]:
    """Run Optuna Bayesian optimization inside an outer training fold (zero leakage)."""
    seed = int(config.get("random_seed", 42))
    trials = n_trials if n_trials is not None else int(config["optuna"]["n_trials"])
    if model_name == "mlp":
        trials = min(trials, 8)

    folds = cached_inner_folds if cached_inner_folds is not None else prepare_inner_cv_folds(
        X_train, y_train, preproc_cfg, config
    )

    n_neg = int((y_train == 0).sum())
    n_pos = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = n_neg / n_pos

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, model_name, config)
        scores: List[float] = []
        for X_tr_p, y_tr_p, X_val_p, y_val_in, _ in folds:
            clf = _instantiate_model(model_name, params, seed=seed, scale_pos_weight=scale_pos_weight)
            clf.fit(X_tr_p, y_tr_p)
            y_prob = clf.predict_proba(X_val_p)[:, 1]
            scores.append(float(average_precision_score(y_val_in, y_prob)))
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=trials, show_progress_bar=False)

    best_params = dict(study.best_params)
    if model_name == "mlp":
        mlp_cfg = config.get("mlp", {})
        best_params.setdefault("focal_alpha", float(mlp_cfg.get("focal_alpha", 0.80)))
        best_params.setdefault("weight_decay", float(mlp_cfg.get("weight_decay", 1e-2)))
        best_params.setdefault("epochs", int(mlp_cfg.get("epochs", 60)))
        best_params.setdefault("patience", int(mlp_cfg.get("patience", 10)))
        best_params.setdefault("batch_size", int(mlp_cfg.get("batch_size", 64)))

    return best_params, float(study.best_value)


def fit_and_predict_stacking_with_calibration(
    base_model_params: Dict[str, Dict[str, Any]],
    X_train: Any,
    y_train: np.ndarray,
    X_test: Any,
    preproc_cfg: Dict[str, Any],
    config: Dict[str, Any],
    cached_inner_folds: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a Level-1 Stacking Ensemble with Platt sigmoid probability calibration."""
    seed = int(config.get("random_seed", 42))
    inner_splits = int(config["cv"]["inner_splits"])
    inner_cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)

    folds = cached_inner_folds if cached_inner_folds is not None else prepare_inner_cv_folds(
        X_train, y_train, preproc_cfg, config
    )

    model_names = list(base_model_params.keys())
    n_train = len(y_train)
    oof_meta_X = np.zeros((n_train, len(model_names)), dtype=np.float64)
    test_meta_X = np.zeros((len(X_test), len(model_names)), dtype=np.float64)

    n_neg = int((y_train == 0).sum())
    n_pos = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = n_neg / n_pos

    # Fit outer preprocessing once on full outer training fold
    steps_full = build_preprocessing_steps(
        imputer_name=preproc_cfg["imputer"],
        selector_name=preproc_cfg["selector"],
        sampler_name=preproc_cfg["sampler"],
        use_cleaning=True,
        config=config,
    )
    X_tr_full, y_tr_full = X_train, y_train
    X_te_full = X_test
    for step_name, step in steps_full:
        if step_name == "sampler":
            X_tr_full, y_tr_full = step.fit_resample(X_tr_full, y_tr_full)
        else:
            X_tr_full = step.fit_transform(X_tr_full, y_tr_full)
            X_te_full = step.transform(X_te_full)

    for m_idx, m_name in enumerate(model_names):
        params = base_model_params[m_name]
        for X_tr_p, y_tr_p, X_val_p, _, val_idx in folds:
            clf = _instantiate_model(m_name, params, seed=seed, scale_pos_weight=scale_pos_weight)
            clf.fit(X_tr_p, y_tr_p)
            oof_meta_X[val_idx, m_idx] = clf.predict_proba(X_val_p)[:, 1]

        clf_full = _instantiate_model(m_name, params, seed=seed, scale_pos_weight=scale_pos_weight)
        clf_full.fit(X_tr_full, y_tr_full)
        test_meta_X[:, m_idx] = clf_full.predict_proba(X_te_full)[:, 1]

    # Fit Level-1 Meta-Learner
    meta_learner = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
    meta_learner.fit(oof_meta_X, y_train)
    uncalibrated_probs = meta_learner.predict_proba(test_meta_X)[:, 1]

    # Platt sigmoid calibration on meta-learner log-odds using inner OOF predictions
    meta_oof_logits = np.zeros(n_train, dtype=np.float64)
    for tr_idx, val_idx in inner_cv.split(oof_meta_X, y_train):
        m_clone = clone(meta_learner)
        m_clone.fit(oof_meta_X[tr_idx], y_train[tr_idx])
        meta_oof_logits[val_idx] = m_clone.decision_function(oof_meta_X[val_idx])

    platt = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    platt.fit(meta_oof_logits.reshape(-1, 1), y_train)
    test_logits = meta_learner.decision_function(test_meta_X).reshape(-1, 1)
    calibrated_probs = platt.predict_proba(test_logits)[:, 1]

    return uncalibrated_probs, calibrated_probs
