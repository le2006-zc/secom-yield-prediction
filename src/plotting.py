"""All figures use held-out scores except the explicitly labeled policy search."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.calibration import calibration_curve
from src.metrics import OUT, NAMES

FIG = Path("figures")
INK, TEAL, RED = "#193455", "#00887e", "#ce4934"
COLORS = [INK, "#6a83b1", TEAL, "#92802c", "#804ea3", "#b85686", "#569eb8", RED]
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "text.color": INK,
        "axes.labelcolor": INK,
        "font.size": 10,
        "legend.frameon": False,
        "axes.edgecolor": "#a0aabb",
    }
)


def save(name):
    FIG.mkdir(exist_ok=True)
    plt.savefig(FIG / (name + ".png"), dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close()


def overview(X, f):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.3), layout="constrained")
    rates = X.isna().mean().sort_values(ascending=False) * 100
    a.fill_between(range(len(rates)), rates, color=TEAL)
    a.axhline(50, color=RED, ls="--", label="Training filter • 50%")
    a.set(
        title="Missingness by sensor", xlabel="Sensor rank", ylabel="Missing values (%)"
    )
    a.legend()
    bars = b.barh(["Pass", "Fail"], np.bincount(f.y), color=[INK, RED], height=0.52)
    b.bar_label(
        bars, labels=[f"{n:,}   ({n/len(f):.2%})" for n in np.bincount(f.y)], padding=5
    )
    b.set(xlim=(0, 2050), title="Final test outcomes", xlabel="Production records")
    save("eda")
    ab = pd.read_csv(OUT / "ablation.csv").query("metric == 'AP'")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, r in enumerate(ab.itertuples()):
        ax.plot([r.lower, r.upper], [i, i], color=INK, lw=2)
        ax.scatter(r.pooled, i, color=TEAL if i else RED, s=55, zorder=3)
    ax.axvline(ab.pooled.iloc[0], ls="--", color=RED, alpha=0.6)
    ax.set(
        yticks=range(len(ab)),
        yticklabels=ab.name,
        title="One-factor changes to weighted XGBoost",
        xlabel="Pooled average precision  •  95% bootstrap interval",
    )
    ax.invert_yaxis()
    save("ablation")


def discrimination(f, bands):
    grid = np.linspace(0, 1, 101)
    for j, name in enumerate(["roc", "pr"]):
        fig, axes = plt.subplots(
            2, 4, figsize=(13, 6), layout="constrained", sharex=True, sharey=True
        )
        for ax, m, c in zip(axes.flat, NAMES, COLORS):
            if j:
                precision, recall, _ = precision_recall_curve(f.y, f[m])
                ax.step(recall[::-1], precision[::-1], where="pre", color=c, lw=1.3)
                ax.axhline(f.y.mean(), ls=":", color=INK)
            else:
                ax.plot(*roc_curve(f.y, f[m])[:2], color=c, lw=1.6)
                ax.plot([0, 1], [0, 1], ls=":", color=INK)
            ax.fill_between(grid, *bands[m][:, j], color=c, alpha=0.19)
            ax.set(title=m, xlim=(0, 1), ylim=(0, 1.02))
        fig.supxlabel("Recall" if j else "False positive rate")
        fig.supylabel("Precision" if j else "True positive rate")
        fig.suptitle(
            ("Precision–recall" if j else "ROC")
            + "   /   pooled outer predictions with pointwise 95% bands",
            weight="bold",
        )
        save(name)


def policies(f):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m, c in zip(["Stack", "Platt"], [INK, RED]):
        frac, mean = calibration_curve(f.y, f[m], n_bins=10, strategy="quantile")
        ax.plot(mean, frac, "o-", color=c, label=m)
    ax.plot([0, 0.8], [0, 0.8], ls=":", color=TEAL, label="Ideal")
    ax.set(
        title="Reliability by score decile",
        xlabel="Mean predicted score",
        ylabel="Observed failure fraction",
    )
    ax.legend()
    save("calibration")
    d = pd.read_csv(OUT / "policy_search.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, (r, part) in zip(axes, d.groupby("ratio")):
        for (k, g), color in zip(part.groupby("fold"), COLORS):
            ax.step(
                g.threshold,
                g.cost,
                where="pre",
                color=color,
                alpha=0.8,
                label=f"Fold {int(k)+1}",
            )
            ax.scatter(g.chosen.iloc[0], g.cost.min(), color=color, s=40, zorder=4)
        ax.set(
            title=f"Miss penalty ×{r}",
            xlabel="Decision threshold",
            ylabel="Inner cost per record",
        )
        ax.legend(ncol=2, fontsize=8)
    fig.suptitle(
        "Training-only policy search   /   dots mark fold minima", weight="bold"
    )
    save("cost")


def explanations(X, f):
    import shap

    values = pd.read_csv(OUT / "shap.csv", index_col=0)
    bias = values.pop("bias")
    phi = values.fillna(0)
    importance = phi.abs().mean().sort_values(ascending=False)
    importance.to_csv(OUT / "importance.csv", header=["mean_abs_shap"])
    exp = shap.Explanation(
        values=phi.to_numpy(),
        base_values=bias.to_numpy(),
        data=X[phi.columns].to_numpy(),
        feature_names=list(phi.columns),
    )
    np.random.seed(42)
    shap.plots.beeswarm(
        exp,
        max_display=12,
        show=False,
        group_remaining_features=False,
        plot_size=(8, 5.8),
    )
    plt.title("Held-out XGBoost contributions")
    plt.xlabel("TreeSHAP contribution to failure log-odds")
    save("beeswarm")
    case = int(f.loc[f.y == 1, "XGB"].idxmax())
    shap.plots.waterfall(exp[case], max_display=10, show=False)
    plt.gcf().suptitle(
        f"Failed record {case}   /   XGBoost score {f.XGB[case]:.3f}",
        y=1.06,
        weight="bold",
    )
    save("waterfall")
    pd.DataFrame(dict(raw=X.loc[case, phi.columns], shap=phi.loc[case])).sort_values(
        "shap", key=abs, ascending=False
    ).to_csv(OUT / "case.csv", index_label="sensor")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    for ax, m in zip(axes, importance.index[:3]):
        z = X[m].dropna()
        low, high = z.quantile([0.1, 0.9])
        ax.axvspan(low, high, color=TEAL, alpha=0.11)
        ax.axhline(0, color=INK, ls=":", lw=1)
        ax.scatter(
            z, phi.loc[z.index, m], s=7, alpha=0.28, color=INK, edgecolors="none"
        )
        for bound in [low, high]:
            ax.axvline(bound, color=TEAL, ls="--")
        ax.set(title=m, xlabel=f"Raw reading   •   P10–90 [{low:.4g}, {high:.4g}]")
        ax.set_xlim(*z.quantile([0.005, 0.995]))
        ax.ticklabel_format(useOffset=False, axis="x")
        ax.locator_params(axis="x", nbins=4)
    axes[0].set_ylabel("TreeSHAP  /  log-odds")
    fig.suptitle(
        "Central 99% of readings   /   shading marks the central 80%", weight="bold"
    )
    save("dependence")
    audit = pd.read_csv(OUT / "window_audit.csv")
    sensor = audit.sensor.value_counts().index[0]
    subset = audit[audit.sensor == sensor].sort_values("fold")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    y = np.arange(len(subset))
    cut = np.where(subset.direction == "high", subset.p90, subset.p10)
    ax.scatter(cut, y, color=INK, s=56)
    ax.set(
        yticks=y,
        yticklabels=[f"Fold {k+1}" for k in subset.fold],
        xlabel="Raw reading",
        title=f"{sensor}  /  training cutoffs",
    )
    for offset, rate, c, label in [
        (-0.16, subset.events / subset.flagged, RED, "Flagged tail"),
        (0.16, subset.other_events / subset.others, TEAL, "Other observed"),
    ]:
        bx.barh(y + offset, rate * 100, height=0.29, color=c, label=label)
    bx.set(yticks=[], xlabel="Observed failure rate (%)", title="Held-out records")
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    save("window")
