from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def model_feature_importance(
    model: Any,
    feature_names: list[str],
    x_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_).ravel()
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        values = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef).ravel()
    elif x_eval is not None and y_eval is not None:
        perm = permutation_importance(model, x_eval, y_eval, n_repeats=6, random_state=42, n_jobs=1)
        values = np.asarray(perm.importances_mean).ravel()
    else:
        raise ValueError(
            "Cannot compute feature importances for this model without permutation fallback data."
        )

    top = pd.DataFrame({"feature": feature_names, "importance": values})
    top = top.sort_values("importance", ascending=False).reset_index(drop=True)
    return top


def save_feature_importance_plot(
    importance_df: pd.DataFrame,
    output_dir: str | Path,
    model_name: str,
    top_n: int = 20,
) -> None:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    top = importance_df.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top["feature"], top["importance"], color="#1f77b4")
    ax.set_title(f"{model_name} Top-{top_n} Feature Importance")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(out_dir / f"feature_importance_{model_name}.png", dpi=180)
    plt.close(fig)


def maybe_run_shap(
    model: Any,
    x_background: np.ndarray,
    x_explain: np.ndarray,
    feature_names: list[str],
    output_dir: str | Path,
    model_name: str,
) -> bool:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _positive_class_values(values: Any) -> np.ndarray:
        if isinstance(values, list):
            values = values[-1]
        elif hasattr(values, "values"):
            values = values.values
        arr = np.asarray(values)
        if arr.ndim == 3:
            return arr[:, :, -1]
        return arr

    try:
        import shap

        max_bg = min(400, len(x_background))
        max_ex = min(200, len(x_explain))
        bg = x_background[:max_bg]
        ex = x_explain[:max_ex]

        if hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(ex)
            shap_values = _positive_class_values(shap_values)
        else:
            # Generic fallback explainer for non-tree models.
            explainer = shap.Explainer(model.predict, bg)
            shap_values = _positive_class_values(explainer(ex))

        plt.figure()
        shap.summary_plot(shap_values, ex, feature_names=feature_names, show=False, max_display=20)
        plt.tight_layout()
        plt.savefig(out_dir / f"shap_summary_{model_name}.png", dpi=180, bbox_inches="tight")
        plt.savefig(out_dir / "shap_summary.png", dpi=180, bbox_inches="tight")
        plt.close()
        return True
    except Exception as ex:  # pragma: no cover - environment dependent.
        warnings.warn(f"SHAP explanation skipped ({type(ex).__name__}: {ex})", RuntimeWarning)
        return False
