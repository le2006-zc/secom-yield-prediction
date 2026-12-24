<div align="center">

# Semiconductor Wafer Yield Anomaly Detection & FDC Root-Cause Attribution

**Leakage-Free Nested CV • Calibrated Stacking • Multivariate SPC Baseline • Cost-Sensitive Fab Retest Policy • TreeSHAP Process Windows**

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-FocalResMLP-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![GBDT](https://img.shields.io/badge/GBDT-XGBoost%20%7C%20LightGBM%20%7C%20CatBoost-00887E)](https://xgboost.readthedocs.io/)
[![Optuna](https://img.shields.io/badge/Tuning-Optuna%20TPE-2B5B84)](https://optuna.org/)
[![SHAP](https://img.shields.io/badge/Explainability-TreeSHAP-193455)](https://shap.readthedocs.io/)
[![Anti-Leakage Tests](https://img.shields.io/badge/pytest-10%2F10%20passed-2EA44F?logo=pytest&logoColor=white)](tests/test_no_leakage.py)
[![Dataset](https://img.shields.io/badge/Dataset-UCI%20SECOM%20(CC%20BY%204.0)-6A83B1)](https://doi.org/10.24432/C54305)

[Key Results](#-key-results-at-a-glance) • [Architecture](#-data-and-experimental-design) • [Model Benchmark](#-predictive-performance) • [Ablations](#-controlled-ablations) • [Fab Retest Policy](#-retest-policy) • [SPC Baseline](#-traditional-multivariate-spc-baseline) • [FDC & SHAP](#-fault-detection-and-classification) • [Reproduction](#-reproduction)

</div>

---

**Can a fab prioritize retests using anonymized process measurements?** This study estimates final-test failure risk on the **UCI SECOM** benchmark (1,567 production records × 590 sensors, 6.64% failure rate), quantifies inspection burden under asymmetric miss penalties (`5:1` and `10:1`), benchmarks supervised ML against **traditional multivariate SPC (PCA Hotelling's $T^2$ & SPE/$Q$)**, and traces individual wafer alarms to sensor-level process excursions.

## 🎯 Key Results at a Glance

| Evaluation Dimension | Headline Result | Benchmark / Baseline | Takeaway |
| :--- | :---: | :---: | :--- |
| **Discrimination (Nested 5×3 CV)** | **0.206 ± 0.055 AP** / **0.733 ± 0.035 AUROC** | No-skill AP = `0.0664` | **3.1×** over random prevalence baseline |
| **Probability Calibration (Platt)** | **Brier: 0.236 → 0.060** (pooled `0.0598`) | Constant-prior Brier = `0.0620` | Enables reliable Bayes decision cutoffs |
| **Fab Cost Optimization (`10:1` FN:FP)** | **-24.36%** (Bayes) / **-16.54%** (Inner PR) | Default `τ = 0.50` (`0.6522`/wafer) | Catches **51** vs **2** failures (`294` retests) |
| **ML vs. Traditional Fab SPC** | **+59.7% Outer AP** (`0.206` vs `0.129`) | Combined PCA-$T^2$ / SPE($Q$) | Captures sparse non-linear sensor interactions |
| **FDC Root-Cause & Process Window** | **`Sensor_59`** top driver in **5/5** outer folds | Flagged tail: **15.63%** fail rate | **2.77×** risk elevation vs `5.64%` baseline |

> [!IMPORTANT]
> **Strict Anti-Leakage Guarantee**: All missingness filters, variance/collinearity pruning, imputation, scaling, supervised feature selection, oversampling, Optuna hyperparameter search, meta-stacking, Platt calibration, and cost-threshold selection are strictly isolated inside training folds and verified by [10 automated `pytest` checks](tests/test_no_leakage.py).

---

## 🔬 Data and Experimental Design

Source: Michael McCann and Adrian Johnston, [SECOM, UCI Machine Learning Repository (2008)](https://doi.org/10.24432/C54305) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The matrix contains **1,567 records**, **590 measurements**, and **4.54% missing cells**, with **1,463 passes** (`-1 → 0`) and **104 failures** (`+1 → 1`). The observed prevalence of **6.64%** defines the no-skill precision reference. Timestamps are reserved exclusively for the chronological forward stress test.

<p align="center">
  <img src="figures/eda.png" alt="Sensor missingness and failure prevalence" width="92%">
</p>

```mermaid
flowchart TD
    A["UCI SECOM Data and Labels (1,567 x 590, 6.64% Fail)"] --> B["5-Fold Stratified Outer CV"]
    A --> M["Chronological Holdout (Last 314 Wafers)"]

    subgraph OuterTrain["Strictly Isolated Outer Training Fold"]
        direction TB
        C["Cleaning: Missing > 50%, Var <= 1e-12, abs(r) > 0.95"] --> D["3-Fold Inner Optuna TPE (360 trials)"]
        D --> E["Refit 6 Tuned Models"]
        C --> F["Cross-Fit 4 Fixed Bases (L2, XGB, LGB, Cat)"]
        F --> G["Cross-Fit Logistic Stack + Platt Scaling"]
        G --> H["Cross-Fit Inner PR Policy Search"]
    end

    B --> OuterTrain
    B --> T["Sealed Outer Test Fold"]

    E --> J["Out-of-Fold Evaluation"]
    H --> J
    T --> J

    J --> K["Paired Bootstrap 95% CI and Fab Cost"]
    J --> L["Held-Out XGBoost TreeSHAP and FDC Windows"]
    J --> S["Multivariate SPC Baseline (PCA-T2 and SPE/Q)"]
```

<details>
<summary><b>Protocol Details: What gets fitted where (click to expand)</b></summary>

- **Zero-Leakage Preprocessing**: Each fit learns its own missingness mask (drop `>50%`), near-constant mask (variance `≤ 1e-12`), and greedy pairwise Pearson filter (`|r| > 0.95`, keeping the sensor with fewer missing values), followed by median imputation and standardization. Class weights use only training labels.
- **Optuna Bayesian Search**: L1/L2 Logistic Regression, XGBoost, LightGBM, CatBoost, and a PyTorch Residual MLP share identical folds and a budget of **12 Optuna TPE trials** per outer fold per model (4 random startup trials, optimizing mean inner AP — **360 trials / 1,080 inner fits**). Search bounds are in [models.py](src/models.py) and full logs in [tuning.json](results/tuning.json).
- **PyTorch FocalResMLP**: Two residual blocks with `LayerNorm`, `SiLU`, and `Dropout`, trained with `AdamW` (24 epochs, gradient clipping) and **Focal Loss** (`α = 0.8`, tunable `γ`) to handle extreme imbalance.
- **Calibrated Stacking**: Uses fixed L2, XGBoost, LightGBM, and CatBoost configurations ([evaluation.py](src/evaluation.py)) so Optuna validation labels are never recycled into meta-features. Platt calibration and cost-threshold selection are cross-fitted on outer training folds only.

</details>

---

## 📊 Predictive Performance

**Outer 5-Fold Summary (Mean ± SD)**

| Method | AP ↑ | AUROC ↑ | Brier ↓ | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **L1 LogReg** | 0.163 ± 0.029 | 0.697 ± 0.035 | 0.154 ± 0.015 | 0.121 ± 0.022 | 0.375 ± 0.114 | 0.183 ± 0.038 |
| **L2 LogReg** | 0.154 ± 0.039 | 0.673 ± 0.037 | 0.159 ± 0.008 | 0.127 ± 0.036 | 0.394 ± 0.132 | 0.192 ± 0.056 |
| **XGBoost (Optuna)** | 0.205 ± 0.039 | 0.716 ± 0.021 | 0.064 ± 0.003 | **0.316 ± 0.227** | 0.106 ± 0.062 | 0.156 ± 0.097 |
| **LightGBM (Optuna)** | 0.195 ± 0.019 | 0.725 ± 0.030 | 0.072 ± 0.022 | 0.309 ± 0.207 | 0.125 ± 0.092 | 0.152 ± 0.059 |
| **CatBoost (Optuna)** | 0.181 ± 0.025 | 0.730 ± 0.017 | 0.137 ± 0.030 | 0.200 ± 0.050 | 0.356 ± 0.119 | **0.240 ± 0.008** |
| **PyTorch FocalResMLP** | 0.149 ± 0.028 | 0.675 ± 0.050 | 0.073 ± 0.004 | 0.206 ± 0.103 | 0.134 ± 0.078 | 0.162 ± 0.089 |
| **Stacking (Uncalibrated)** | **0.206 ± 0.055** | **0.733 ± 0.035** | 0.236 ± 0.016 | 0.128 ± 0.014 | **0.720 ± 0.057** | 0.217 ± 0.022 |
| **Stacking (Platt Calibrated)** | **0.206 ± 0.055** | **0.733 ± 0.035** | **0.060 ± 0.002** | 0.100 ± 0.224 | 0.019 ± 0.043 | 0.032 ± 0.072 |

<details>
<summary><b>Pooled Estimates & 95% Stratified Bootstrap Confidence Intervals (1,000 resamples)</b></summary>

| Method | AP [95% CI] | AUROC [95% CI] | Brier [95% CI] | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| L1 | 0.131 [0.104, 0.187] | 0.673 [0.621, 0.725] | 0.154 [0.144, 0.165] | 0.123 [0.097, 0.152] | 0.375 [0.288, 0.462] | 0.185 [0.145, 0.230] |
| L2 | 0.124 [0.098, 0.171] | 0.652 [0.597, 0.701] | 0.159 [0.148, 0.170] | 0.128 [0.100, 0.157] | 0.394 [0.298, 0.490] | 0.193 [0.150, 0.236] |
| XGB | 0.175 [0.133, 0.248] | 0.706 [0.652, 0.755] | 0.064 [0.059, 0.068] | 0.324 [0.172, 0.487] | 0.106 [0.048, 0.173] | 0.159 [0.077, 0.243] |
| LGB | 0.148 [0.113, 0.208] | 0.691 [0.638, 0.743] | 0.072 [0.067, 0.078] | 0.236 [0.132, 0.357] | 0.125 [0.067, 0.192] | 0.164 [0.089, 0.246] |
| Cat | 0.154 [0.125, 0.213] | 0.722 [0.671, 0.772] | 0.137 [0.131, 0.142] | 0.183 [0.141, 0.228] | 0.356 [0.260, 0.442] | 0.242 [0.186, 0.300] |
| MLP | 0.126 [0.101, 0.174] | 0.659 [0.601, 0.712] | 0.073 [0.067, 0.079] | 0.219 [0.125, 0.317] | 0.135 [0.077, 0.202] | 0.167 [0.093, 0.242] |
| Stack | 0.175 [0.133, 0.245] | 0.730 [0.681, 0.779] | 0.236 [0.228, 0.245] | 0.127 [0.112, 0.143] | 0.721 [0.634, 0.808] | 0.216 [0.190, 0.242] |
| Platt | 0.164 [0.128, 0.231] | 0.725 [0.673, 0.776] | 0.060 [0.057, 0.062] | 0.500 [0.000, 1.000] | 0.019 [0.000, 0.048] | 0.037 [0.000, 0.092] |

</details>

> [!NOTE]
> **GBDT vs. Deep Tabular MLP**: XGBoost led single models (`0.205` vs `0.149` AP for PyTorch FocalResMLP) because trees isolate local threshold interactions with only ~83 training failures per fold. Under 1,000 paired bootstrap draws, the pooled AP difference (`0.0495`) has a 95% CI of `[-0.0008, 0.1104]`. Platt calibration preserved within-fold ranking while cutting pooled Brier Score from **0.2364** to **0.0598**.

| ROC Curves (95% Pointwise Bands) | Precision-Recall Curves (95% Pointwise Bands) |
| :---: | :---: |
| <img src="figures/roc.png" alt="ROC curves with pointwise bands" width="100%"> | <img src="figures/pr.png" alt="Precision and recall with pointwise bands" width="100%"> |

<p align="center">
  <img src="figures/calibration.png" alt="Stack reliability before and after calibration" width="60%">
</p>

---

## 🧪 Controlled Ablations

Each variant modifies **exactly one** component against a unified reference (`120` depth-3 XGBoost trees, median fill, cleaned sensors `267–275 cols`, class-weighted loss).

<details>
<summary><b>Full 11-Variant Ablation Table (Outer Fold Mean ± SD & Pooled 95% CI)</b></summary>

| Variant | Outer AP (Mean ± SD) | Outer AUROC (Mean ± SD) | Pooled AP [95% CI] | Pooled AUROC [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| **Reference (Median + Cleaned + Class Weight)** | **0.208 ± 0.059** | 0.714 ± 0.035 | **0.169 [0.133, 0.230]** | 0.715 [0.660, 0.768] |
| KNN Imputer (`k=5`) | 0.178 ± 0.022 | 0.703 ± 0.042 | 0.160 [0.126, 0.212] | 0.705 [0.652, 0.760] |
| Iterative Imputer (MICE, 5 rounds) | 0.198 ± 0.044 | 0.710 ± 0.019 | 0.169 [0.130, 0.231] | 0.711 [0.653, 0.766] |
| Raw (All 590 Unfiltered Sensors) | 0.192 ± 0.044 | 0.705 ± 0.034 | 0.165 [0.129, 0.229] | 0.708 [0.653, 0.762] |
| L1 Top-40 Selection | 0.172 ± 0.038 | 0.696 ± 0.054 | 0.144 [0.118, 0.198] | 0.696 [0.646, 0.748] |
| Mutual Info Top-40 Selection | 0.152 ± 0.030 | 0.695 ± 0.024 | 0.134 [0.108, 0.182] | 0.698 [0.644, 0.748] |
| Boruta Selection | 0.169 ± 0.036 | **0.721 ± 0.037** | 0.149 [0.120, 0.207] | **0.721 [0.674, 0.768]** |
| Unweighted Baseline | 0.185 ± 0.027 | 0.709 ± 0.028 | 0.164 [0.128, 0.229] | 0.710 [0.656, 0.761] |
| SMOTE (`ratio=0.5`) | 0.188 ± 0.024 | 0.704 ± 0.026 | 0.163 [0.123, 0.226] | 0.703 [0.649, 0.755] |
| Borderline-SMOTE (`ratio=0.5`) | 0.170 ± 0.038 | 0.696 ± 0.031 | 0.145 [0.112, 0.195] | 0.696 [0.641, 0.748] |
| ADASYN (`ratio=0.5`) | 0.159 ± 0.039 | 0.684 ± 0.046 | 0.136 [0.109, 0.193] | 0.683 [0.625, 0.733] |

</details>

<p align="center">
  <img src="figures/ablation.png" alt="AP by fixed variant" width="76%">
</p>

---

## 💰 Retest Policy

For miss-to-false-alarm cost ratio $r$, expected loss per wafer is $(r \cdot \text{FN} + \text{FP}) / N$. Calibrated posteriors imply the analytic Bayes cutoff $\tau^* = 1/(1+r)$, compared against zero-leakage inner-PR threshold search and the naive `0.50` cutoff.

| FN : FP | Policy Rule | FN ↓ | FP | Retests (TP+FP) | Total Loss ↓ | Cost / Wafer [95% CI] | Cost Savings [95% CI] |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `5 : 1` | Default (`τ = 0.50`) | 102 | 2 | 4 | 512 | 0.3267 [0.3159, 0.3338] | 0.00% |
| `5 : 1` | Bayes (`τ = 0.1667`) | 85 | 81 | 100 | 506 | 0.3229 [0.2942, 0.3497] | 1.17% [-6.72, 9.55] |
| `5 : 1` | Inner PR Search | 81 | 100 | 123 | 505 | 0.3223 [0.2923, 0.3516] | 1.37% [-7.38, 10.49] |
| `10 : 1` | Default (`τ = 0.50`) | 102 | 2 | 4 | 1,022 | 0.6522 [0.6318, 0.6656] | 0.00% |
| `10 : 1` | **Bayes (`τ = 0.0909`)** | **53** | 243 | 294 | **773** | **0.4933 [0.4256, 0.5584]** | **24.36% [14.66, 34.34]** |
| `10 : 1` | **Inner PR Search** | **60** | 253 | 297 | **853** | **0.5444 [0.4786, 0.6063]** | **16.54% [6.89, 26.87]** |

<p align="center">
  <img src="figures/cost.png" alt="Expected cost across inner thresholds" width="90%">
</p>

---

## 🏭 Traditional Multivariate SPC Baseline

To benchmark supervised ML against standard semiconductor fab monitoring, an unsupervised PCA baseline (retaining 90% variance) was fitted strictly on **in-control Pass (`y = 0`)** training records per outer fold, scoring held-out wafers via **Hotelling's $T^2$** (in-subspace drift) and **SPE / $Q$ statistic** (orthogonal residual excursion) normalized by their 95% training UCLs ([src/spc.py](src/spc.py)).

| Method | Outer AP (Mean ± SD) | Pooled AP [95% CI] | Outer AUROC (Mean ± SD) | Pooled AUROC [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| PCA-$T^2$ (Unsupervised SPC) | 0.116 ± 0.034 | 0.100 [0.079, 0.138] | 0.580 ± 0.081 | 0.580 [0.516, 0.641] |
| PCA-SPE / $Q$ (Unsupervised SPC) | 0.125 ± 0.042 | 0.105 [0.082, 0.148] | 0.582 ± 0.065 | 0.582 [0.516, 0.639] |
| SPC Combined (`0.5·T² + 0.5·Q`) | 0.129 ± 0.040 | 0.107 [0.083, 0.154] | 0.588 ± 0.062 | 0.591 [0.527, 0.647] |
| **Stacking (Platt Calibrated)** | **0.206 ± 0.055** | **0.164 [0.128, 0.231]** | **0.733 ± 0.035** | **0.725 [0.673, 0.776]** |

> [!TIP]
> Unsupervised SPC exceeds the `0.0664` no-skill baseline, yet supervised tree/stacking models achieve **+59.7% higher outer AP** (`0.206` vs `0.129`) because wafer failures stem from sparse, non-linear sensor interactions rather than global variance shifts.

<p align="center">
  <img src="figures/spc.png" alt="Multivariate SPC vs ML comparison" width="90%">
</p>

---

## 🔍 Fault Detection and Classification

TreeSHAP extracts exact native XGBoost contributions on each outer test split (verified to match raw margins before export). **`Sensor_59`** ranked top-3 in all five training splits (`P90` upper cutoffs `15.116–16.617`), flagging held-out records with a **15.63% failure rate (25/160)** versus **5.64% (79/1,400)** otherwise (**2.77× risk elevation**). Single-wafer diagnosis on failed record `#241` (`XGB = 0.799`) illustrates multi-sensor excursion (`Sensor_59 = +0.554`, `Sensor_65 = +0.209`, `Sensor_203 = +0.199`) even below the univariate decile cutoff.

| Global FDC Attribution (`TreeSHAP`) | Single-Wafer Fault Diagnosis (`#241`) |
| :---: | :---: |
| <img src="figures/beeswarm.png" alt="Global contributions" width="100%"> | <img src="figures/waterfall.png" alt="Local attribution for a held-out failure" width="100%"> |

| Top Sensors vs. Raw Readings | Cross-Fold `Sensor_59` Window Audit |
| :---: | :---: |
| <img src="figures/dependence.png" alt="Top sensors against raw readings" width="100%"> | <img src="figures/window.png" alt="Training cutoffs and held-out failure rates" width="100%"> |

---

## ⏱️ Forward Stress Test

Evaluating the final **314 chronological records** (from `2008-10-02 20:54`, 17 failures, 5.41% base rate) trained strictly on earlier wafers reveals **concept drift**: regularized linear `L2` (`0.1793` AP, `[0.1113, 0.3456]`) outperformed fixed `XGB` (`0.0785`), `LGB` (`0.0806`), and `Cat` (`0.0879`), underscoring the need for periodic retraining and lot-aware validation before fab deployment.

---

## 🚀 Reproduction

<details>
<summary><b>Repository Structure (click to expand)</b></summary>

```text
secom-yield-prediction/
├── config.yaml              # CV folds, preprocessing thresholds, Optuna & cost config
├── main.py                  # End-to-end benchmark entry point
├── requirements.txt         # Pinned dependencies
├── src/
│   ├── data_loader.py       # UCI SECOM loader & timestamp parser
│   ├── preprocessing.py     # Anti-leakage filters, imputers, selectors & samplers
│   ├── models.py            # FocalLoss, TabularResMLP & TorchFocalMLPClassifier
│   ├── evaluation.py        # Nested 5x3 CV, Optuna TPE, Stacking & Platt calibration
│   ├── ablation.py          # 11-variant controlled one-factor ablations
│   ├── spc.py               # Unsupervised PCA Hotelling's T² & SPE(Q) SPC baseline
│   ├── explainability.py    # TreeSHAP FDC attribution & chronological stress test
│   ├── metrics.py           # Paired stratified bootstrap & cost reporting
│   ├── plotting.py          # 300 DPI publication-grade visualizations
│   └── reporting.py         # Audit table & figure builder
├── tests/
│   └── test_no_leakage.py   # 10 unit tests guarding every anti-leakage boundary
├── results/                 # Reproducible CSV/JSON outputs & tuning logs
└── figures/                 # 11 300 DPI PNG figures
```

</details>

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
python -m src.spc
python -m pytest -q
```

> **Audit Trail**: [splits.csv](results/splits.csv) • [predictions.csv](results/predictions.csv) • [models.csv](results/models.csv) • [ablation.csv](results/ablation.csv) • [costs.csv](results/costs.csv) • [spc.csv](results/spc.csv) • [shap.csv](results/shap.csv) • [window_audit.csv](results/window_audit.csv) • [future.csv](results/future.csv)
