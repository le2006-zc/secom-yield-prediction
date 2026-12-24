"""Anti-data-leakage unit tests for SECOM preprocessing, resampling, and threshold tuning."""

from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression

from src.evaluation import find_optimal_threshold
from src.preprocessing import (
    CollinearityFilter,
    FeatureSelectorWrapper,
    MissingRateFilter,
    ZeroVarianceFilter,
    build_preprocessing_steps,
)


def _make_synthetic_data(
    n_train: int = 120, n_test: int = 40, n_feat: int = 15, seed: int = 42
):
    rng = np.random.default_rng(seed)
    X_tr = pd.DataFrame(
        rng.normal(0, 1, size=(n_train, n_feat)),
        columns=[f"Sensor_{i}" for i in range(n_feat)],
    )
    X_te = pd.DataFrame(
        rng.normal(0, 1, size=(n_test, n_feat)),
        columns=[f"Sensor_{i}" for i in range(n_feat)],
    )
    y_tr = np.array([0] * (n_train - 15) + [1] * 15)
    y_te = np.array([0] * (n_test - 5) + [1] * 5)
    # Inject signal into Sensor_0
    X_tr.loc[y_tr == 1, "Sensor_0"] += 3.0
    X_te.loc[y_te == 1, "Sensor_0"] += 3.0
    return X_tr, X_te, y_tr, y_te


def test_cleaning_transformers_no_leakage() -> None:
    X_tr, X_te, y_tr, _ = _make_synthetic_data()

    # Corrupt X_te with 100% NaNs in Sensor_1, constant Sensor_2, and collinear Sensor_3
    X_te_corrupt = X_te.copy()
    X_te_corrupt["Sensor_1"] = np.nan
    X_te_corrupt["Sensor_2"] = 0.0
    X_te_corrupt["Sensor_3"] = X_te_corrupt["Sensor_4"]

    for cls in (MissingRateFilter, ZeroVarianceFilter, CollinearityFilter):
        t1 = cls().fit(X_tr, y_tr)
        t2 = cls().fit(X_tr, y_tr)
        np.testing.assert_array_equal(t1.keep_mask_, t2.keep_mask_)
        out_tr = t1.transform(X_tr)
        out_te = t1.transform(X_te_corrupt)
        assert out_tr.shape[1] == out_te.shape[1]


def test_scaler_imputer_no_leakage() -> None:
    X_tr, X_te, y_tr, _ = _make_synthetic_data()
    X_tr.iloc[0, 0] = np.nan

    # Extreme outlier in test fold must not affect training imputer/scaler
    X_te_extreme = X_te.copy()
    X_te_extreme.iloc[:, 0] = 1e9

    steps = build_preprocessing_steps(
        imputer_name="median", selector_name="none", sampler_name="none"
    )
    pipe = ImbPipeline(steps)
    X_tr_out = pipe.fit_transform(X_tr, y_tr)

    # Fit on X_tr alone -> check imputer statistics match X_tr median
    expected_median = float(X_tr["Sensor_0"].median())
    fitted_median = float(pipe.named_steps["imputer"].statistics_[0])
    assert np.isclose(fitted_median, expected_median)
    assert np.all(np.isfinite(X_tr_out))
    # Transforming X_te_extreme does not alter fitted scaler center
    _ = pipe.transform(X_te_extreme)
    expected_center = X_tr["Sensor_0"].fillna(expected_median).mean()
    assert np.isclose(pipe.named_steps["scaler"].mean_[0], expected_center)
    assert np.isclose(
        float(pipe.named_steps["imputer"].statistics_[0]), expected_median
    )


def test_feature_selector_no_leakage() -> None:
    X_tr, X_te, y_tr, y_te = _make_synthetic_data()
    for method in ("l1", "mi"):
        sel = FeatureSelectorWrapper(method=method, k=5, random_state=42)
        sel.fit(X_tr.to_numpy(), y_tr)
        mask_before = sel.support_mask_.copy()

        # Transforming corrupted/permuted test set never alters support mask
        _ = sel.transform(X_te.to_numpy() * 1000.0)
        np.testing.assert_array_equal(sel.support_mask_, mask_before)
        assert int(mask_before.sum()) == 5


def test_smote_pipeline_only_resamples_train() -> None:
    X_tr, X_te, y_tr, y_te = _make_synthetic_data()
    steps = build_preprocessing_steps(
        imputer_name="median", selector_name="l1", sampler_name="smote"
    )
    pipe = ImbPipeline(
        steps + [("clf", LogisticRegression(max_iter=500, random_state=42))]
    )
    pipe.fit(X_tr, y_tr)

    added = int((y_tr == 0).sum() * 0.5) - y_tr.sum()
    assert pipe.named_steps["sampler"].sampling_strategy_[1] == added
    probs = pipe.predict_proba(X_te)[:, 1]
    assert probs.shape == (len(X_te),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_policy_never_sees_validation_rows(monkeypatch):
    from src import evaluation

    train, _, y, _ = _make_synthetic_data()
    train.index += 1000
    seen = []

    def spy(x, target, valid, cfg, seed):
        assert set(x.index).isdisjoint(valid.index)
        np.testing.assert_array_equal(target, y[x.index - 1000])
        seen.extend(valid.index)
        return None, valid.index.to_numpy() / 2000

    monkeypatch.setattr(evaluation, "fit_stack", spy)
    scores = evaluation.policy_scores(train, y, {"cv": {"inner_splits": 3}}, 42)
    assert sorted(seen) == list(train.index)
    np.testing.assert_allclose(scores, train.index / 2000)


def test_threshold_matches_direct_count_with_ties():
    y = np.array([0, 1, 1, 0, 0, 0])
    p = np.array([0.1, 0.3, 0.5, 0.3, 0.1, 0.8])
    for ratio in (0.1, 5, 10):
        tau, df = find_optimal_threshold(y, p, ratio)
        actual = [
            np.mean(ratio * y * (p < t) + (1 - y) * (p >= t)) for t in df.threshold
        ]
        np.testing.assert_allclose(df.cost, actual)
        assert tau == df.threshold[np.argmin(actual)] or df.cost[
            df.threshold == tau
        ].iat[0] == min(actual)


def test_bootstrap_against_sklearn():
    from src.metrics import bootstrap, weights, score

    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.2, 0.2, 0.3, 0.5, 0.2, 0.8])
    w = weights(y, 20, 42)
    got, _, _ = bootstrap(y, p, w)
    ref = [score(np.repeat(y, r), np.repeat(p, r)) for r in w]
    np.testing.assert_allclose(got, ref)


def test_saved_run():
    import json
    from src.evaluation import OUT, MODELS
    from scipy.special import expit
    import pytest

    if not (OUT / "splits.csv").exists():
        pytest.skip("Run main.py to check artifacts")
    f = pd.read_csv(OUT / "predictions.csv")
    audit = pd.read_csv(OUT / "splits.csv")
    assert f.row.is_unique and len(f) == 1567 and f.y.sum() == 104
    assert f.notna().all().all()
    for k, group in audit.groupby("fold"):
        assert group.row.is_unique
        assert set(group.row) == set(f.row[f.fold != k])
        assert group.inner.nunique() >= 2
    history = json.loads((OUT / "tuning.json").read_text())
    assert len(history) == len(MODELS) * f.fold.nunique()
    for study in history:
        assert (
            study["best"] == max(study["trials"], key=lambda t: t["mean_AP"])["params"]
        )
    phi = pd.read_csv(OUT / "shap.csv", index_col=0)
    np.testing.assert_allclose(expit(phi.sum(axis=1)), f.XGB, atol=1e-5)
    curves = pd.read_csv(OUT / "policy_search.csv")
    for (k, r), group in curves.groupby(["fold", "ratio"]):
        tau = group.loc[group.cost == group.cost.min(), "threshold"].max()
        np.testing.assert_allclose(f.loc[f.fold == k, f"tau{r}"], tau)

    for k, g in audit.groupby("fold"):
        for ratio in curves.ratio.unique():
            tau, checked = find_optimal_threshold(
                f.y.to_numpy()[g.row], g.policy_score.to_numpy(), ratio
            )
            reported = curves[(curves.fold == k) & (curves.ratio == ratio)]
            np.testing.assert_allclose(checked.cost, reported.cost)
            np.testing.assert_allclose(tau, reported.chosen)
    for item in pd.read_csv(OUT / "costs.csv").itertuples():
        cutoff = {
            "Default": 0.5,
            "Inner PR": f[f"tau{item.ratio}"],
            "Bayes": 1 / (1 + item.ratio),
        }[item.rule]
        decision = f.Platt >= cutoff
        assert item.FN == ((~decision) & (f.y == 1)).sum()
        assert item.FP == (decision & (f.y == 0)).sum()
        assert np.isclose(item.pooled, (item.FN * item.ratio + item.FP) / len(f))


def test_calibration_rebuilds_stack(monkeypatch):
    from src import evaluation

    train, valid, y, _ = _make_synthetic_data()
    valid.index += 300
    seen = []

    def spy(x, target, test, cfg, seed):
        assert set(x.index).isdisjoint(test.index)
        seen.extend(test.index)
        return np.zeros(len(test))

    monkeypatch.setattr(evaluation, "meta_logits", spy)
    _, calibrated = evaluation.fit_stack(
        train, y, valid, {"cv": {"inner_splits": 3}}, 42
    )
    assert sorted(seen) == sorted(list(train.index) + list(valid.index))
    np.testing.assert_allclose(calibrated, y.mean(), atol=0.001)


def test_spc_fits_only_in_control_train():
    from src.spc import MultivariateSPC

    X_tr, X_te, y_tr, _ = _make_synthetic_data()
    # Corrupt Fail (y_tr == 1) rows and test rows with extreme outliers;
    # MultivariateSPC must fit strictly on y_tr == 0 rows only.
    X_tr_mod = X_tr.copy()
    X_tr_mod.loc[y_tr == 1, :] = 1e6
    X_te_mod = X_te.copy()
    X_te_mod.iloc[:, :] = 1e6

    spc_clean = MultivariateSPC().fit(X_tr.to_numpy(), y_tr)
    spc_mod = MultivariateSPC().fit(X_tr_mod.to_numpy(), y_tr)

    np.testing.assert_allclose(spc_clean.ucl_t2_, spc_mod.ucl_t2_)
    np.testing.assert_allclose(spc_clean.ucl_spe_, spc_mod.ucl_spe_)
    _ = spc_mod.score(X_te_mod.to_numpy())
    np.testing.assert_allclose(spc_clean.ucl_t2_, spc_mod.ucl_t2_)

