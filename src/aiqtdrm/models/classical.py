from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


def build_classical_models(random_state: int = 42) -> dict[str, Any]:
    models: dict[str, Any] = {
        "RandomForest": RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=1,
        ),
        "SVM-RBF": SVC(
            kernel="rbf",
            C=3.0,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=random_state,
        ),
        "NeuralNetwork-MLP": MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            alpha=1e-4,
            learning_rate_init=1e-3,
            max_iter=80,
            random_state=random_state,
        ),
    }
    return models


def maybe_add_advanced_models(models: dict[str, Any], random_state: int = 42) -> dict[str, Any]:
    out = dict(models)
    try:
        from xgboost import XGBClassifier

        out["XGBoost"] = XGBClassifier(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1,
        )
    except Exception:
        pass

    try:
        from lightgbm import LGBMClassifier

        out["LightGBM"] = LGBMClassifier(
            n_estimators=600,
            num_leaves=63,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=1,
            verbosity=-1,
        )
    except Exception:
        pass

    return out
