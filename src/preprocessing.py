"""Strictly anti-leakage preprocessing and feature engineering for SECOM sensor data."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, BorderlineSMOTE, SMOTE

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression

from sklearn.preprocessing import StandardScaler


def _to_dataframe(
    X: np.ndarray | pd.DataFrame, feature_names: Optional[List[str]] = None
) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X.copy()
    cols = (
        feature_names
        if feature_names is not None
        else [f"Sensor_{i}" for i in range(X.shape[1])]
    )
    return pd.DataFrame(X, columns=cols)


class MissingRateFilter(BaseEstimator, TransformerMixin):
    """Drop sensors whose training-fold missing rate exceeds `max_missing_rate`."""

    def __init__(self, max_missing_rate: float = 0.50) -> None:
        self.max_missing_rate = max_missing_rate

    def fit(self, X: np.ndarray | pd.DataFrame, y: Any = None) -> "MissingRateFilter":
        df = _to_dataframe(X)
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)
        missing_rates = df.isna().mean(axis=0).to_numpy()
        self.keep_mask_ = missing_rates <= self.max_missing_rate
        if not np.any(self.keep_mask_):
            # Safety fallback: keep the lowest-missing column
            self.keep_mask_[int(np.argmin(missing_rates))] = True
        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        arr = (
            X.to_numpy(dtype=np.float64)
            if isinstance(X, pd.DataFrame)
            else np.asarray(X, dtype=np.float64)
        )
        return arr[:, self.keep_mask_]

    def get_feature_names_out(
        self, input_features: Optional[List[str]] = None
    ) -> np.ndarray:
        feats = (
            np.asarray(input_features, dtype=object)
            if input_features is not None
            else self.feature_names_in_
        )
        return feats[self.keep_mask_]


class ZeroVarianceFilter(BaseEstimator, TransformerMixin):
    """Drop constant or near-zero-variance sensors estimated strictly on the training fold."""

    def __init__(self, threshold: float = 1e-12) -> None:
        self.threshold = threshold

    def fit(self, X: np.ndarray | pd.DataFrame, y: Any = None) -> "ZeroVarianceFilter":
        df = _to_dataframe(X)
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)
        variances = df.var(axis=0, skipna=True).fillna(0.0).to_numpy()
        self.keep_mask_ = variances > self.threshold
        if not np.any(self.keep_mask_):
            self.keep_mask_[int(np.argmax(variances))] = True
        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        arr = (
            X.to_numpy(dtype=np.float64)
            if isinstance(X, pd.DataFrame)
            else np.asarray(X, dtype=np.float64)
        )
        return arr[:, self.keep_mask_]

    def get_feature_names_out(
        self, input_features: Optional[List[str]] = None
    ) -> np.ndarray:
        feats = (
            np.asarray(input_features, dtype=object)
            if input_features is not None
            else self.feature_names_in_
        )
        return feats[self.keep_mask_]


class CollinearityFilter(BaseEstimator, TransformerMixin):
    """Drop one feature from each highly correlated pair (|r| > corr_threshold) on the training fold."""

    def __init__(self, corr_threshold: float = 0.95) -> None:
        self.corr_threshold = corr_threshold

    def fit(self, X: np.ndarray | pd.DataFrame, y: Any = None) -> "CollinearityFilter":
        df = _to_dataframe(X)
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)
        # Pairwise correlation on training fold only
        corr_matrix = df.corr().abs().fillna(0.0).to_numpy()
        n_features = corr_matrix.shape[0]
        missing_rates = df.isna().mean(axis=0).to_numpy()

        drop_flags = np.zeros(n_features, dtype=bool)
        for i in range(n_features):
            if drop_flags[i]:
                continue
            for j in range(i + 1, n_features):
                if drop_flags[j]:
                    continue
                if corr_matrix[i, j] > self.corr_threshold:
                    # Drop whichever has higher missing rate (tie-break: later index j)
                    if missing_rates[j] >= missing_rates[i]:
                        drop_flags[j] = True
                    else:
                        drop_flags[i] = True
                        break

        self.keep_mask_ = ~drop_flags
        if not np.any(self.keep_mask_):
            self.keep_mask_[0] = True
        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        arr = (
            X.to_numpy(dtype=np.float64)
            if isinstance(X, pd.DataFrame)
            else np.asarray(X, dtype=np.float64)
        )
        return arr[:, self.keep_mask_]

    def get_feature_names_out(
        self, input_features: Optional[List[str]] = None
    ) -> np.ndarray:
        feats = (
            np.asarray(input_features, dtype=object)
            if input_features is not None
            else self.feature_names_in_
        )
        return feats[self.keep_mask_]


class FeatureSelectorWrapper(BaseEstimator, TransformerMixin):
    """Unified wrapper supporting L1 logistic selection, mutual information, Boruta or pass-through."""

    def __init__(self, method: str = "l1", k: int = 40, random_state: int = 42) -> None:
        self.method = method
        self.k = k
        self.random_state = random_state

    def fit(
        self, X: np.ndarray | pd.DataFrame, y: np.ndarray | pd.Series
    ) -> "FeatureSelectorWrapper":
        arr = (
            X.to_numpy(dtype=np.float64)
            if isinstance(X, pd.DataFrame)
            else np.asarray(X, dtype=np.float64)
        )
        n_features = arr.shape[1]
        self.n_features_in_ = n_features
        self.feature_names_in_ = (
            np.asarray(X.columns, dtype=object)
            if isinstance(X, pd.DataFrame)
            else np.asarray([f"f_{i}" for i in range(n_features)], dtype=object)
        )
        y_arr = np.asarray(y, dtype=np.int64)
        k_eff = min(self.k, n_features)

        if self.method == "none":
            self.support_mask_ = np.ones(n_features, dtype=bool)
        elif self.method == "l1":
            arr_clipped = np.clip(arr, -10.0, 10.0)
            clf = LogisticRegression(
                penalty="l1",
                solver="liblinear",
                C=0.20,
                class_weight="balanced",
                random_state=self.random_state,
                tol=1e-3,
                max_iter=1000,
            )
            clf.fit(arr_clipped, y_arr)
            coefs = np.abs(clf.coef_[0])
            non_zero_idx = np.where(coefs > 1e-8)[0]
            if len(non_zero_idx) >= 10:
                # Take top k_eff among non-zero coefficients
                top_idx = non_zero_idx[np.argsort(coefs[non_zero_idx])[::-1][:k_eff]]
            else:
                top_idx = np.argsort(coefs)[::-1][:k_eff]
            self.support_mask_ = np.zeros(n_features, dtype=bool)
            self.support_mask_[top_idx] = True
        elif self.method == "mi":
            selector = SelectKBest(
                score_func=lambda X_in, y_in: mutual_info_classif(
                    X_in, y_in, random_state=self.random_state
                ),
                k=k_eff,
            )
            selector.fit(arr, y_arr)
            self.support_mask_ = selector.get_support()
        elif self.method == "boruta":
            from boruta import BorutaPy
            from sklearn.ensemble import RandomForestClassifier

            forest = RandomForestClassifier(
                max_depth=5, class_weight="balanced", n_jobs=1
            )
            selector = BorutaPy(
                forest, n_estimators=120, max_iter=30, random_state=self.random_state
            )
            selector.fit(arr, y_arr)
            self.support_mask_ = selector.support_ | selector.support_weak_
            if not self.support_mask_.any():
                self.support_mask_ = selector.ranking_ == selector.ranking_.min()
        else:
            raise ValueError(f"Unknown feature selection method: {self.method}")

        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        arr = (
            X.to_numpy(dtype=np.float64)
            if isinstance(X, pd.DataFrame)
            else np.asarray(X, dtype=np.float64)
        )
        return arr[:, self.support_mask_]

    def get_feature_names_out(
        self, input_features: Optional[List[str]] = None
    ) -> np.ndarray:
        feats = (
            np.asarray(input_features, dtype=object)
            if input_features is not None
            else self.feature_names_in_
        )
        return feats[self.support_mask_]


def build_imputer(imputer_name: str, seed: int = 42) -> Any:
    if imputer_name == "median":
        return SimpleImputer(strategy="median")
    if imputer_name == "knn":
        return KNNImputer(n_neighbors=5, weights="distance")
    if imputer_name == "mice":
        return IterativeImputer(
            max_iter=5,
            n_nearest_features=20,
            initial_strategy="median",
            random_state=seed,
        )
    raise ValueError(f"Unknown imputer: {imputer_name}")


def build_sampler(sampler_name: str, seed: int = 42) -> Any:
    if sampler_name in ("none", "class_weight"):
        return None
    if sampler_name == "smote":
        return SMOTE(sampling_strategy=0.5, k_neighbors=5, random_state=seed)
    if sampler_name == "borderline_smote":
        return BorderlineSMOTE(sampling_strategy=0.5, k_neighbors=5, random_state=seed)
    if sampler_name == "adasyn":
        return ADASYN(sampling_strategy=0.5, n_neighbors=5, random_state=seed)
    raise ValueError(f"Unknown sampler: {sampler_name}")


def build_preprocessing_steps(
    imputer_name: str = "median",
    selector_name: str = "l1",
    sampler_name: str = "class_weight",
    use_cleaning: bool = True,
    config: Optional[Dict[str, Any]] = None,
) -> List[Tuple[str, Any]]:
    """Return ordered (name, transformer/sampler) steps for an imblearn Pipeline."""
    cfg = config or {}
    pre_cfg = cfg.get("preprocessing", {})
    seed = int(cfg.get("random_seed", 42))

    steps: List[Tuple[str, Any]] = []
    if use_cleaning:
        steps.append(
            ("missing_filter", MissingRateFilter(pre_cfg.get("max_missing_rate", 0.50)))
        )
        steps.append(
            (
                "zero_var_filter",
                ZeroVarianceFilter(pre_cfg.get("zero_var_threshold", 1e-12)),
            )
        )
        steps.append(
            (
                "collinearity_filter",
                CollinearityFilter(pre_cfg.get("corr_threshold", 0.95)),
            )
        )

    if imputer_name == "knn":
        steps.append(("distance_scale", StandardScaler()))
    steps.append(("imputer", build_imputer(imputer_name, seed=seed)))
    steps.append(("scaler", StandardScaler()))

    if selector_name != "none":
        steps.append(
            (
                "selector",
                FeatureSelectorWrapper(
                    method=selector_name,
                    k=int(pre_cfg.get("top_k_features", 40)),
                    random_state=seed,
                ),
            )
        )

    sampler = build_sampler(sampler_name, seed=seed)
    if sampler is not None:
        steps.append(("sampler", sampler))

    return steps


def get_selected_feature_names(
    fitted_pipeline: Any, initial_feature_names: List[str]
) -> List[str]:
    """Trace surviving Sensor_XXX names through fitted cleaning and selection steps."""
    names = np.asarray(initial_feature_names, dtype=object)
    for step_name, step in fitted_pipeline.steps:
        if step_name in (
            "missing_filter",
            "zero_var_filter",
            "collinearity_filter",
            "selector",
        ):
            names = step.get_feature_names_out(names)
    return list(names)
