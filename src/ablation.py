"""Prespecified one-factor comparisons. No winner is fed back into the benchmark."""

import pandas as pd
from imblearn.pipeline import Pipeline
from xgboost import XGBClassifier
from src.evaluation import splits, OUT
from src.preprocessing import build_preprocessing_steps

# Median / cleaned / all retained / class weights form the common reference.
VARIANTS = {
    "Reference": {},
    "KNN": {"imputer_name": "knn"},
    "Iterative": {"imputer_name": "mice"},
    "Raw": {"use_cleaning": False},
    "L1 top": {"selector_name": "l1"},
    "MI top": {"selector_name": "mi"},
    "Boruta": {"selector_name": "boruta"},
    "Unweighted": {"sampler_name": "none"},
    "SMOTE": {"sampler_name": "smote"},
    "Borderline": {"sampler_name": "borderline_smote"},
    "ADASYN": {"sampler_name": "adasyn"},
}


def ablate(X, y, cfg):
    seed = cfg["random_seed"]
    scores = pd.DataFrame(dict(row=range(len(y)), y=y))
    details = []
    for label, opts in VARIANTS.items():
        print("Ablation", label, flush=True)
        for k, (a, b) in enumerate(splits(y, cfg["cv"]["outer_splits"], seed)):
            settings = {"selector_name": "none", **opts}
            steps = build_preprocessing_steps(config=cfg, **settings)
            weight = (
                (y[a] == 0).sum() / y[a].sum()
                if opts.get("sampler_name", "class_weight") == "class_weight"
                else 1
            )
            clf = XGBClassifier(
                n_estimators=120,
                max_depth=3,
                learning_rate=0.06,
                scale_pos_weight=weight,
                random_state=seed,
                n_jobs=1,
            )
            pipe = Pipeline(steps + [("classifier", clf)])
            pipe.fit(X.iloc[a], y[a])
            scores.loc[b, label] = pipe.predict_proba(X.iloc[b])[:, 1]
            scores.loc[b, "fold"] = k
            details.append(
                dict(
                    variant=label,
                    fold=k,
                    features=clf.n_features_in_,
                    train=len(a),
                    test=len(b),
                )
            )
        scores.to_csv(OUT / "ablation_predictions.csv", index=False)
    pd.DataFrame(details).to_csv(OUT / "dimensions.csv", index=False)
