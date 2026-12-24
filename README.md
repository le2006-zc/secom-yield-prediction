# Semiconductor Wafer Yield Anomaly Detection & FDC Root-Cause Attribution

**Can a fab prioritize retests using anonymized process measurements?** This study estimates final-test failure risk, measures the inspection burden at two miss penalties and traces individual alarms to sensor readings. The decision unit is one SECOM production record, used as a wafer proxy.

The calibrated stack reached **0.206 ± 0.055 AP** across outer folds. At a tenfold miss penalty, training-only threshold search detected 44 of 104 failures with 297 inspections and reduced simulated loss by **16.54%**. A simpler posterior threshold detected 51 failures with 294 inspections, reducing loss by **24.36%**. These are retrospective decisions in normalized cost units.

## Data and experimental design

Michael McCann and Adrian Johnston, [SECOM, UCI Machine Learning Repository (2008)](https://doi.org/10.24432/C54305), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The two source files are checked against SHA-256 digests. The matrix contains 1,567 records, 590 measurements and 4.54% missing cells. The separate label file supplies 1,463 passes (−1 → 0), 104 failures (+1 → 1) and timestamps. All row and sensor IDs are zero-based. Timestamps are reserved for the forward test. The observed prevalence of 6.64% gives the no-skill precision reference.

![Sensor missingness and failure prevalence](figures/eda.png)

```mermaid
flowchart TD
    A[UCI data and labels] --> B[Five stratified outer splits]
    B --> C[Outer training rows]
    B --> T[Sealed outer test rows]
    C --> D[Three-fold inner AP search]
    D --> E[Refit six tuned models]
    C --> F[Cross-fit four fixed bases and logistic stack]
    F --> G[Cross-fit whole stack logits for Platt scaling]
    G --> H[Cross-fit calibrated scores for policy search]
    C --> I[Independent fixed ablations]
    E --> J[Score once per held-out row]
    H --> J
    I --> J
    T --> J
    J --> K[Paired bootstrap and decision costs]
    J --> L[Held-out XGBoost TreeSHAP]
    A --> M[Separate chronological holdout]
```

### What gets fitted where

- Every fit learns its own missingness mask (drop >50%), near-constant mask (variance ≤ 1e−12) and greedy pairwise Pearson filter (|r| > 0.95, prefer fewer missing values). Median imputation and standardization follow. Inner training matrices are cached in memory across trials for exactly the same split. Class weights use only its training labels.
- L1 and L2 logistic regression, XGBoost, LightGBM, CatBoost and a PyTorch residual MLP share folds, predictors and a budget of 12 Optuna trials per outer fold per model. TPE starts with four random trials. The objective is mean inner average precision (AP). This yields 360 trials and 1,080 validation fits. Search bounds are in [models.py](src/models.py) and all trial scores in [tuning.json](results/tuning.json).
- The network uses two residual blocks with LayerNorm, SiLU and dropout. AdamW trains for 24 epochs with gradient clipping. Focal loss weights the positive class by 0.8 and scales the binary cross-entropy by (1 − pₜ)^γ. Width, learning rate, dropout and γ are tuned. The other models use balanced weights.
- Stacking uses fixed L2, XGBoost, LightGBM and CatBoost configurations defined in [evaluation.py](src/evaluation.py). A balanced logistic meta-model learns from out-of-fold base probabilities. Each Platt calibration split rebuilds all base and meta fits. A further cross-fit of this calibrated procedure supplies threshold-search scores. Each outer fold refits the procedure on its training rows before testing. This isolates calibration and policy selection from the outer labels and avoids recycling winning trials as base features.
- Eleven fixed ablations run on the same outer splits. Their scores never select a configuration for the main comparison.

## Predictive performance

Outer folds, mean ± SD

| Method | AP | AUROC | Brier | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| L1 | 0.163 ± 0.029 | 0.697 ± 0.035 | 0.154 ± 0.015 | 0.121 ± 0.022 | 0.375 ± 0.114 | 0.183 ± 0.038 |
| L2 | 0.154 ± 0.039 | 0.673 ± 0.037 | 0.159 ± 0.008 | 0.127 ± 0.036 | 0.394 ± 0.132 | 0.192 ± 0.056 |
| XGB | 0.205 ± 0.039 | 0.716 ± 0.021 | 0.064 ± 0.003 | 0.316 ± 0.227 | 0.106 ± 0.062 | 0.156 ± 0.097 |
| LGB | 0.195 ± 0.019 | 0.725 ± 0.030 | 0.072 ± 0.022 | 0.309 ± 0.207 | 0.125 ± 0.092 | 0.152 ± 0.059 |
| Cat | 0.181 ± 0.025 | 0.730 ± 0.017 | 0.137 ± 0.030 | 0.200 ± 0.050 | 0.356 ± 0.119 | 0.240 ± 0.008 |
| MLP | 0.149 ± 0.028 | 0.675 ± 0.050 | 0.073 ± 0.004 | 0.206 ± 0.103 | 0.134 ± 0.078 | 0.162 ± 0.089 |
| Stack | 0.206 ± 0.055 | 0.733 ± 0.035 | 0.236 ± 0.016 | 0.128 ± 0.014 | 0.720 ± 0.057 | 0.217 ± 0.022 |
| Platt | 0.206 ± 0.055 | 0.733 ± 0.035 | 0.060 ± 0.002 | 0.100 ± 0.224 | 0.019 ± 0.043 | 0.032 ± 0.072 |

<details>
<summary>Pooled estimates and 95% bootstrap intervals</summary>

| Method | AP | AUROC | Brier | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| L1 | 0.131 [0.104, 0.187] | 0.673 [0.621, 0.725] | 0.154 [0.144, 0.165] | 0.123 [0.097, 0.152] | 0.375 [0.288, 0.462] | 0.185 [0.145, 0.230] |
| L2 | 0.124 [0.098, 0.171] | 0.652 [0.597, 0.701] | 0.159 [0.148, 0.170] | 0.128 [0.100, 0.157] | 0.394 [0.298, 0.490] | 0.193 [0.150, 0.236] |
| XGB | 0.175 [0.133, 0.248] | 0.706 [0.652, 0.755] | 0.064 [0.059, 0.068] | 0.324 [0.172, 0.487] | 0.106 [0.048, 0.173] | 0.159 [0.077, 0.243] |
| LGB | 0.148 [0.113, 0.208] | 0.691 [0.638, 0.743] | 0.072 [0.067, 0.078] | 0.236 [0.132, 0.357] | 0.125 [0.067, 0.192] | 0.164 [0.089, 0.246] |
| Cat | 0.154 [0.125, 0.213] | 0.722 [0.671, 0.772] | 0.137 [0.131, 0.142] | 0.183 [0.141, 0.228] | 0.356 [0.260, 0.442] | 0.242 [0.186, 0.300] |
| MLP | 0.126 [0.101, 0.174] | 0.659 [0.601, 0.712] | 0.073 [0.067, 0.079] | 0.219 [0.125, 0.317] | 0.135 [0.077, 0.202] | 0.167 [0.093, 0.242] |
| Stack | 0.175 [0.133, 0.245] | 0.730 [0.681, 0.779] | 0.236 [0.228, 0.245] | 0.127 [0.112, 0.143] | 0.721 [0.634, 0.808] | 0.216 [0.190, 0.242] |
| Platt | 0.164 [0.128, 0.231] | 0.725 [0.673, 0.776] | 0.060 [0.057, 0.062] | 0.500 [0.000, 1.000] | 0.019 [0.000, 0.048] | 0.037 [0.000, 0.092] |

</details>

AP uses non-interpolated precision weighted by increments in recall. Brier is mean squared probability error (lower is better). Precision, recall and F1 use 0.5, with zero assigned when there are no alerts. The five-fold mean ± sample SD describes split variation. Pooled estimates combine all held-out rows. The 95% percentile intervals use 1,000 paired, class-stratified resamples of those rows with a fixed failure count. They condition on fitted predictors, omit retraining variability and assume exchangeable records. Pointwise bands below use the same resamples. Fold-specific score scales can change pooled ranking.

XGBoost led the single models by mean AP (0.205 vs 0.149 for the MLP). Trees can capture local threshold effects with few observations. A dense network must estimate many interactions from roughly 83 failures per training fold. The paired pooled AP difference of 0.0495 has a 95% interval of [−0.0008, 0.1104], leaving the ordering uncertain. The raw stack narrowly led pooled AP. Calibration preserved within-fold ranking and reduced pooled Brier from 0.2364 to 0.0598, near the constant-prevalence reference of 0.0620. Different calibration maps shifted the relative order across folds.

![ROC curves with pointwise bands](figures/roc.png)
![Precision and recall with pointwise bands](figures/pr.png)
![Stack reliability before and after calibration](figures/calibration.png)

## Controlled ablations

The reference uses 120 depth-three XGBoost trees, learning rate 0.06, median fill, all cleaned sensors and a training-fold negative-to-positive weight ratio. Each variant changes one component. Raw skips the three filters. KNN uses five distance-weighted neighbors after scaling. Iterative uses five chained-regression rounds at most and 20 neighboring predictors, with a single completed matrix. L1 ranks absolute logistic coefficients, MI ranks univariate mutual information, both capped at 40. Boruta uses 120 depth-five forest trees, up to 30 iterations, retaining confirmed and tentative features with best-rank fallback. Synthetic samplers replace weighting and request a minority-to-majority ratio of 0.5.

Outer folds, mean ± SD

| Method | AP | AUROC | Brier | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Reference | 0.208 ± 0.059 | 0.714 ± 0.035 | 0.076 ± 0.005 | 0.310 ± 0.126 | 0.183 ± 0.023 | 0.224 ± 0.044 |
| KNN | 0.178 ± 0.022 | 0.703 ± 0.042 | 0.077 ± 0.005 | 0.243 ± 0.043 | 0.174 ± 0.058 | 0.199 ± 0.050 |
| Iterative | 0.198 ± 0.044 | 0.710 ± 0.019 | 0.077 ± 0.005 | 0.264 ± 0.052 | 0.182 ± 0.038 | 0.213 ± 0.037 |
| Raw | 0.192 ± 0.044 | 0.705 ± 0.034 | 0.076 ± 0.005 | 0.289 ± 0.111 | 0.163 ± 0.042 | 0.203 ± 0.052 |
| L1 top | 0.172 ± 0.038 | 0.696 ± 0.054 | 0.097 ± 0.006 | 0.180 ± 0.058 | 0.232 ± 0.094 | 0.201 ± 0.070 |
| MI top | 0.152 ± 0.030 | 0.695 ± 0.024 | 0.102 ± 0.006 | 0.131 ± 0.051 | 0.191 ± 0.074 | 0.155 ± 0.060 |
| Boruta | 0.169 ± 0.036 | 0.721 ± 0.037 | 0.112 ± 0.008 | 0.137 ± 0.036 | 0.279 ± 0.060 | 0.183 ± 0.045 |
| Unweighted | 0.185 ± 0.027 | 0.709 ± 0.028 | 0.060 ± 0.002 | 0.133 ± 0.183 | 0.020 ± 0.027 | 0.034 ± 0.047 |
| SMOTE | 0.188 ± 0.024 | 0.704 ± 0.026 | 0.067 ± 0.004 | 0.340 ± 0.202 | 0.087 ± 0.022 | 0.133 ± 0.034 |
| Borderline | 0.170 ± 0.038 | 0.696 ± 0.031 | 0.069 ± 0.006 | 0.284 ± 0.160 | 0.115 ± 0.025 | 0.159 ± 0.053 |
| ADASYN | 0.159 ± 0.039 | 0.684 ± 0.046 | 0.070 ± 0.004 | 0.178 ± 0.206 | 0.058 ± 0.053 | 0.084 ± 0.077 |

<details>
<summary>Pooled estimates and 95% bootstrap intervals</summary>

| Method | AP | AUROC | Brier | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Reference | 0.169 [0.133, 0.230] | 0.715 [0.660, 0.768] | 0.076 [0.071, 0.081] | 0.275 [0.177, 0.371] | 0.183 [0.106, 0.260] | 0.220 [0.137, 0.305] |
| KNN | 0.160 [0.126, 0.212] | 0.705 [0.652, 0.760] | 0.077 [0.072, 0.082] | 0.243 [0.153, 0.333] | 0.173 [0.106, 0.250] | 0.202 [0.124, 0.277] |
| Iterative | 0.169 [0.130, 0.231] | 0.711 [0.653, 0.766] | 0.077 [0.072, 0.082] | 0.257 [0.160, 0.350] | 0.183 [0.106, 0.260] | 0.213 [0.129, 0.297] |
| Raw | 0.165 [0.129, 0.229] | 0.708 [0.653, 0.762] | 0.076 [0.070, 0.081] | 0.262 [0.159, 0.371] | 0.163 [0.096, 0.240] | 0.201 [0.118, 0.284] |
| L1 top | 0.144 [0.118, 0.198] | 0.696 [0.646, 0.748] | 0.097 [0.091, 0.105] | 0.176 [0.121, 0.234] | 0.231 [0.154, 0.317] | 0.200 [0.139, 0.266] |
| MI top | 0.134 [0.108, 0.182] | 0.698 [0.644, 0.748] | 0.102 [0.095, 0.109] | 0.130 [0.083, 0.178] | 0.192 [0.115, 0.279] | 0.155 [0.099, 0.215] |
| Boruta | 0.149 [0.120, 0.207] | 0.721 [0.674, 0.768] | 0.112 [0.103, 0.120] | 0.136 [0.096, 0.175] | 0.279 [0.192, 0.365] | 0.182 [0.128, 0.235] |
| Unweighted | 0.164 [0.128, 0.229] | 0.710 [0.656, 0.761] | 0.060 [0.058, 0.063] | 0.286 [0.000, 0.667] | 0.019 [0.000, 0.048] | 0.036 [0.000, 0.091] |
| SMOTE | 0.163 [0.123, 0.226] | 0.703 [0.649, 0.755] | 0.067 [0.063, 0.071] | 0.281 [0.133, 0.435] | 0.087 [0.038, 0.144] | 0.132 [0.059, 0.214] |
| Borderline | 0.145 [0.112, 0.195] | 0.696 [0.641, 0.748] | 0.069 [0.064, 0.074] | 0.231 [0.123, 0.341] | 0.115 [0.058, 0.183] | 0.154 [0.079, 0.229] |
| ADASYN | 0.136 [0.109, 0.193] | 0.683 [0.625, 0.733] | 0.070 [0.065, 0.074] | 0.171 [0.062, 0.294] | 0.058 [0.019, 0.106] | 0.086 [0.029, 0.155] |

</details>

The reference retained 267–275 columns and reached the highest pooled AP in this series (0.1688). Reducing the data to 40 MI features gave 0.1345. Unweighted training traded slightly lower AP for lower Brier. Iterative imputation reached its five-round cap in all five folds without satisfying the early stopping tolerance. Its result describes a bounded approximation.

![AP by fixed variant](figures/ablation.png)

## Retest policy

For each miss penalty r, the loss per record is **(r × FN + FP) / N**. A correct decision carries zero incremental penalty. One unit is one unnecessary retest. Perfectly calibrated posteriors imply the Bayes cutoff 1/(1+r). The empirical alternative scans all inner precision–recall breakpoints plus an all-pass option. Equal costs favor fewer alerts. Each selected threshold is frozen for its outer test fold. Savings compare aggregate cost with the same calibrated stack at 0.5. Alert volume includes both true and false positives.

| FN / FP | Rule | FN | FP | Retests | Total loss | Cost per row [95% CI] | Savings [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | Default | 102 | 2 | 4 | 512 | 0.3267 [0.3159, 0.3338] | 0.00% [0.00, 0.00] |
| 5 | Bayes | 85 | 81 | 100 | 506 | 0.3229 [0.2942, 0.3497] | 1.17% [-6.72, 9.55] |
| 5 | Inner PR | 81 | 100 | 123 | 505 | 0.3223 [0.2923, 0.3516] | 1.37% [-7.38, 10.49] |
| 10 | Default | 102 | 2 | 4 | 1022 | 0.6522 [0.6318, 0.6656] | 0.00% [0.00, 0.00] |
| 10 | Bayes | 53 | 243 | 294 | 773 | 0.4933 [0.4256, 0.5584] | 24.36% [14.66, 34.34] |
| 10 | Inner PR | 60 | 253 | 297 | 853 | 0.5444 [0.4786, 0.6063] | 16.54% [6.89, 26.87] |

At 10×, the PR search thresholds ranged from 0.0701 to 0.1221. Compared with the default, 42 additional failures were caught at the price of 251 additional false alarms. The net saving was 169 units. The analytic cutoff of 0.0909 performed better on this sample. Limited positive counts can make the empirical minimum unstable. At 5×, the search saved seven units and its interval includes a loss. A facility with a retest cap below 19% should evaluate capacity explicitly before adopting either 10× rule. The simulated costs omit queueing, retest errors and downstream handling.

![Expected cost across inner thresholds](figures/cost.png)

## Fault detection and classification

TreeSHAP uses native XGBoost contributions on each outer test split. A filtered sensor contributes zero in that fold. The base margin plus all contributions reproduces the raw margin, verified before export. The sigmoid of this margin is a weighted XGBoost score. The calibrated stack drives the separate retest policy.

![Global contributions](figures/beeswarm.png)
![Top sensors against raw readings](figures/dependence.png)

The leading feature was Sensor_59. Dependence panels zoom to the central 99% of observed readings. Shading shows descriptive percentiles. To check a candidate warning rule independently, a separate fixed XGBoost model selected three sensors on each training split and chose the tail with higher mean training SHAP (below P10 or above P90, inclusive). Sensor_59 appeared in all five splits with upper cutoffs from 15.116 to 16.617. Held-out failures occurred in **25/160 (15.63%)** flagged records versus **79/1,400 (5.64%)** other observed records. Seven missing readings were excluded. The 2.77× rate ratio is exploratory. Establishing a physical safety limit requires a signal dictionary and process intervention data.

![Training cutoffs and held-out failure rates](figures/window.png)

![Local attribution for a held-out failure](figures/waterfall.png)

Record 241 was selected as the highest-scoring held-out failure for XGBoost. Its XGBoost score was 0.799 and the calibrated stack assigned 0.365. Sensor_59 contributed +0.554 log-odds at 9.2082, **below** that fold’s upper-decile warning level. Sensor_65 and Sensor_203 added +0.209 and +0.199. This example shows why a single tail rule misses some failures. An engineer could check measurement quality, neighboring lots and chamber histories before testing a mechanism. Selecting an extreme case illustrates diagnosis and cannot estimate typical detection performance.

## Traditional multivariate SPC baseline

To benchmark supervised ML against standard fab monitoring, an unsupervised PCA baseline (retaining 90% variance) was fitted strictly on **in-control Pass (`y = 0`)** training records per outer fold, scoring held-out wafers via **Hotelling's $T^2$** (in-subspace drift) and **SPE / $Q$ statistic** (orthogonal residual excursion) normalized by their 95% training UCLs (`src/spc.py`).

| Method | Outer AP (Mean ± SD) | Pooled AP [95% CI] | Outer AUROC (Mean ± SD) | Pooled AUROC [95% CI] |
| --- | :---: | :---: | :---: | :---: |
| PCA-T² (Unsupervised SPC) | 0.116 ± 0.034 | 0.100 [0.079, 0.138] | 0.580 ± 0.081 | 0.580 [0.516, 0.641] |
| PCA-SPE / Q (Unsupervised SPC) | 0.125 ± 0.042 | 0.105 [0.082, 0.148] | 0.582 ± 0.065 | 0.582 [0.516, 0.639] |
| SPC Combined (0.5·T² + 0.5·Q) | 0.129 ± 0.040 | 0.107 [0.083, 0.154] | 0.588 ± 0.062 | 0.591 [0.527, 0.647] |
| **Stacking (Platt Calibrated)** | **0.206 ± 0.055** | **0.164 [0.128, 0.231]** | **0.733 ± 0.035** | **0.725 [0.673, 0.776]** |

Unsupervised SPC beats the 0.0664 no-skill baseline, yet supervised tree/stacking models achieve **+59.7% higher outer AP** (`0.206` vs `0.129`) because yield failures are driven by sparse, non-linear sensor interactions rather than global variance shifts.

![Multivariate SPC vs ML comparison](figures/spc.png)

## Forward stress test

The last 314 observations by timestamp (from 2008-10-02 20:54) contained 17 failures, a 5.41% base rate. Four fixed base configurations were fitted on earlier rows only. This is a separate stress test with a different training protocol. L2 led on this split. The wide intervals and the change in model ordering argue for repeated forward validation before deployment.

| Fixed model | AP | 95% interval |
| --- | --- | --- |
| L2 | 0.1793 | [0.1113, 0.3456] |
| XGB | 0.0785 | [0.0616, 0.1273] |
| LGB | 0.0806 | [0.0623, 0.1331] |
| Cat | 0.0879 | [0.0626, 0.1866] |

The source lacks lot, chamber, recipe, physical units and per-signal availability information. Random splits can share production conditions. Even a chronological holdout cannot establish that every measurement exists at dispatch time. A deployment study would freeze an observation cutoff, hold out complete lots, evaluate alert capacity and validate suspected excursions against equipment logs and controlled process experiments.

## Reproduction

Tested on Apple Silicon with Python 3.13.9 and CPU training. On macOS install the OpenMP runtime for the boosting libraries if needed (`brew install libomp`). From the repository root run

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
python -m pytest -q
```

The first run fetches the [official archive](https://archive.ics.uci.edu/static/public/179/secom.zip) if the raw files are absent. For offline use place both original files in `data/raw/`. Set `workers: 1` in [config.yaml](config.yaml) on memory-limited machines. Seed 42 controls splits and search. Platform-specific numerical libraries may affect ties. Tables here describe the reference run. The command regenerates CSV, JSON and 300 DPI PNG outputs.

### Audit trail

- [Fold assignments](results/splits.csv), [held-out predictions](results/predictions.csv), [fold metrics](results/models_folds.csv) and [all intervals](results/models.csv)
- [Ablation scores](results/ablation.csv), [retained dimensions](results/dimensions.csv) and [paired AP differences](results/paired_AP.csv)
- [Policy search](results/policy_search.csv), [thresholds and errors by fold](results/cost_folds.csv) and [pooled costs](results/costs.csv)
- [SHAP matrix](results/shap.csv), [window checks](results/window_audit.csv), [case contributions](results/case.csv), [multivariate SPC baseline](results/spc.csv), and [chronological metrics](results/future.csv)

