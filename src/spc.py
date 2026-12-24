"""Lightweight multivariate Statistical Process Control (SPC) baseline: PCA Hotelling's T² and SPE/Q."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_secom_data
from src.evaluation import OUT, prepare
from src.metrics import bootstrap, weights

FIG = Path("figures")
INK, TEAL, RED = "#193455", "#00887e", "#ce4934"


class MultivariateSPC:
    """Unsupervised PCA-based Hotelling's T² and SPE (Q) monitor fitted on in-control Pass wafers."""

    def __init__(self, variance_ratio: float = 0.90, ucl_quantile: float = 0.95) -> None:
        self.variance_ratio = variance_ratio
        self.ucl_quantile = ucl_quantile

    def _compute_stats(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_scaled = np.clip(self.scaler_.transform(X), -10.0, 10.0)
        scores = self.pca_.transform(X_scaled)
        recon = self.pca_.inverse_transform(scores)
        t2 = np.sum((scores ** 2) / self.eigvals_, axis=1)
        spe = np.sum((X_scaled - recon) ** 2, axis=1)
        return t2, spe

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "MultivariateSPC":
        in_control = np.asarray(X_train, dtype=np.float64)[np.asarray(y_train) == 0]
        self.scaler_ = StandardScaler().fit(in_control)
        X_in = np.clip(self.scaler_.transform(in_control), -10.0, 10.0)

        self.pca_ = PCA(n_components=self.variance_ratio, svd_solver="full").fit(X_in)
        self.eigvals_ = np.maximum(self.pca_.explained_variance_, 1e-9)

        t2_in, spe_in = self._compute_stats(in_control)
        self.ucl_t2_ = float(np.quantile(t2_in, self.ucl_quantile))
        self.ucl_spe_ = float(np.quantile(spe_in, self.ucl_quantile))
        return self

    def score(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        t2, spe = self._compute_stats(np.asarray(X, dtype=np.float64))
        t2_ratio = t2 / max(self.ucl_t2_, 1e-9)
        spe_ratio = spe / max(self.ucl_spe_, 1e-9)
        return {
            "PCA_T2": t2,
            "PCA_SPE": spe,
            "T2_ratio": t2_ratio,
            "SPE_ratio": spe_ratio,
            "SPC_Combined": 0.5 * t2_ratio + 0.5 * spe_ratio,
            "flag_t2": (t2 > self.ucl_t2_).astype(np.int64),
            "flag_spe": (spe > self.ucl_spe_).astype(np.int64),
        }


def run_spc_baseline(X: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Evaluate PCA-T², PCA-SPE(Q), and Combined SPC on the exact 5 outer folds."""
    preds_frame = pd.read_csv(OUT / "predictions.csv", float_precision="round_trip")
    spc_cols = ["PCA_T2", "PCA_SPE", "SPC_Combined", "T2_ratio", "SPE_ratio", "flag_t2", "flag_spe"]
    out = preds_frame[["row", "y", "fold"]].copy()
    for c in spc_cols:
        out[c] = np.nan

    for k in sorted(out["fold"].unique()):
        tr_idx = out.loc[out["fold"] != k, "row"].to_numpy()
        te_idx = out.loc[out["fold"] == k, "row"].to_numpy()
        y_tr = out.loc[out["fold"] != k, "y"].to_numpy()

        x_tr, x_te, _ = prepare(X.iloc[tr_idx], y_tr, X.iloc[te_idx], cfg)
        monitor = MultivariateSPC(variance_ratio=0.90, ucl_quantile=0.95).fit(x_tr, y_tr)
        res = monitor.score(x_te)
        te_mask = out["fold"] == k
        for c in spc_cols:
            out.loc[te_mask, c] = res[c]

    out.to_csv(OUT / "spc_predictions.csv", index=False)

    y_all = out["y"].to_numpy(dtype=np.int64)
    w = weights(y_all, int(cfg["cv"]["bootstrap_n"]), int(cfg["random_seed"]))
    summary_rows = []
    for key in ["PCA_T2", "PCA_SPE", "SPC_Combined"]:
        p = out[key].to_numpy(dtype=np.float64)
        fold_ap, fold_auc = [], []
        for _, grp in out.groupby("fold"):
            yk = grp["y"].to_numpy(dtype=np.int64)
            pk = grp[key].to_numpy(dtype=np.float64)
            fold_ap.append(float(average_precision_score(yk, pk)))
            fold_auc.append(float(roc_auc_score(yk, pk)))

        boot, _, _ = bootstrap(y_all, p, w, curves=False)
        ap_lo, ap_hi = np.percentile(boot[:, 0], [2.5, 97.5])
        auc_lo, auc_hi = np.percentile(boot[:, 1], [2.5, 97.5])
        summary_rows.append(
            {
                "method": key,
                "ap_mean": float(np.mean(fold_ap)),
                "ap_sd": float(np.std(fold_ap, ddof=1)),
                "ap_pooled": float(average_precision_score(y_all, p)),
                "ap_lower": float(ap_lo),
                "ap_upper": float(ap_hi),
                "auroc_mean": float(np.mean(fold_auc)),
                "auroc_sd": float(np.std(fold_auc, ddof=1)),
                "auroc_pooled": float(roc_auc_score(y_all, p)),
                "auroc_lower": float(auc_lo),
                "auroc_upper": float(auc_hi),
            }
        )

    spc_df = pd.DataFrame(summary_rows)
    spc_df.to_csv(OUT / "spc.csv", index=False)
    _plot_spc_comparison(out, spc_df)
    return spc_df


def _plot_spc_comparison(out: pd.DataFrame, spc_df: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "font.size": 10,
            "legend.frameon": False,
            "axes.edgecolor": "#a0aabb",
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), layout="constrained")

    # Left: Held-out T2/UCL vs SPE/UCL scatter
    pass_mask = out["y"] == 0
    fail_mask = out["y"] == 1
    ax1.scatter(
        out.loc[pass_mask, "T2_ratio"],
        out.loc[pass_mask, "SPE_ratio"],
        s=14,
        alpha=0.35,
        color=INK,
        label="Pass (In-control)",
    )
    ax1.scatter(
        out.loc[fail_mask, "T2_ratio"],
        out.loc[fail_mask, "SPE_ratio"],
        s=28,
        alpha=0.85,
        color=RED,
        label="Fail (Faulty)",
    )
    ax1.axvline(1.0, color=TEAL, ls="--", lw=1.4, label="95% UCL (Ratio = 1.0)")
    ax1.axhline(1.0, color=TEAL, ls="--", lw=1.4)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set(
        title="Held-out PCA Hotelling's T² vs SPE (Q)",
        xlabel="Normalized Hotelling's T² / UCL₉₅ (log scale)",
        ylabel="Normalized SPE (Q) / UCL₉₅ (log scale)",
    )
    ax1.legend(loc="upper left", fontsize=8.8)

    # Right: Outer-fold AP comparison (SPC vs ML)
    models_df = pd.read_csv(OUT / "models.csv").query("metric == 'AP'")
    ml_map = {r.name: (r.mean, r.sd) for r in models_df.itertuples()}
    labels = ["PCA-T²", "PCA-SPE (Q)", "SPC Combined", "L2 LogReg", "XGBoost", "Stack (Platt)"]
    means = [
        float(spc_df.loc[spc_df["method"] == "PCA_T2", "ap_mean"].iloc[0]),
        float(spc_df.loc[spc_df["method"] == "PCA_SPE", "ap_mean"].iloc[0]),
        float(spc_df.loc[spc_df["method"] == "SPC_Combined", "ap_mean"].iloc[0]),
        ml_map["L2"][0],
        ml_map["XGB"][0],
        ml_map["Platt"][0],
    ]
    sds = [
        float(spc_df.loc[spc_df["method"] == "PCA_T2", "ap_sd"].iloc[0]),
        float(spc_df.loc[spc_df["method"] == "PCA_SPE", "ap_sd"].iloc[0]),
        float(spc_df.loc[spc_df["method"] == "SPC_Combined", "ap_sd"].iloc[0]),
        ml_map["L2"][1],
        ml_map["XGB"][1],
        ml_map["Platt"][1],
    ]
    colors = ["#6a83b1", "#6a83b1", "#6a83b1", TEAL, INK, RED]
    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, means, xerr=sds, height=0.56, color=colors, alpha=0.9, capsize=3)
    ax2.axvline(out["y"].mean(), color="#666666", ls=":", lw=1.3, label=f"No-skill ({out['y'].mean():.3f})")
    ax2.set(
        yticks=y_pos,
        yticklabels=labels,
        xlim=(0, max(m + s for m, s in zip(means, sds)) * 1.24),
        title="Traditional Multivariate SPC vs Supervised ML",
        xlabel="5-Fold Outer AP (Mean ± SD)",
    )
    for idx, (m, s) in enumerate(zip(means, sds)):
        ax2.text(m + s + 0.005, idx, f"{m:.3f}", va="center", fontsize=9, fontweight="bold" if idx >= 4 else "normal")
    ax2.legend(loc="lower right", fontsize=8.8)

    FIG.mkdir(exist_ok=True)
    plt.savefig(FIG / "spc.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


if __name__ == "__main__":
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    X, _, _ = load_secom_data(cfg["paths"]["data_dir"] if "paths" in cfg else "data/raw")
    df = run_spc_baseline(X, cfg)
    print(df.to_string(index=False))
