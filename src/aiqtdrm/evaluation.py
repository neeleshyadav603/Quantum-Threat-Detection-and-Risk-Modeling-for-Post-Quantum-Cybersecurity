from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def positive_proba(model: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)
        if proba.ndim == 2 and proba.shape[1] > 1:
            return proba[:, 1]
        return np.asarray(proba).ravel()
    if hasattr(model, "decision_function"):
        decision = np.asarray(model.decision_function(x)).ravel()
        return 1.0 / (1.0 + np.exp(-decision))
    pred = np.asarray(model.predict(x)).astype(float).ravel()
    return pred


def _positive_proba(model: Any, x: np.ndarray) -> np.ndarray:
    return positive_proba(model, x)


def binary_metric_row(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
) -> dict[str, float | str]:
    row: dict[str, float | str] = {
        "model": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    try:
        row["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    except Exception:
        row["roc_auc"] = float("nan")
    return row


def confusion_count_row(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
) -> dict[str, int | str]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "model": model_name,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_binary_model(
    model: Any,
    x_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
    output_dir: str | Path,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    y_pred = np.asarray(model.predict(x_test)).ravel()
    y_prob = positive_proba(model, x_test)
    metrics = binary_metric_row(y_test, y_pred, y_prob, model_name)

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    fig_cm, ax_cm = plt.subplots(figsize=(5, 5))
    disp.plot(ax=ax_cm, colorbar=False, cmap="Blues")
    ax_cm.set_title(f"{model_name} Confusion Matrix")
    fig_cm.tight_layout()
    fig_cm.savefig(output_path / f"cm_{model_name}.png", dpi=180)
    plt.close(fig_cm)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
    ax_roc.plot(fpr, tpr, label=f"{model_name} (AUC={metrics['roc_auc']:.4f})")
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.6)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title(f"{model_name} ROC Curve")
    ax_roc.legend(loc="lower right")
    fig_roc.tight_layout()
    fig_roc.savefig(output_path / f"roc_{model_name}.png", dpi=180)
    plt.close(fig_roc)

    curve_bundle = {"fpr": fpr, "tpr": tpr}
    return metrics, curve_bundle


def compare_model_curves(
    curves: dict[str, dict[str, np.ndarray]],
    model_metrics: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    for model_name, curve in curves.items():
        row = model_metrics.loc[model_metrics["model"] == model_name].iloc[0]
        auc_val = row.get("roc_auc", np.nan)
        label = f"{model_name} (AUC={auc_val:.4f})" if pd.notna(auc_val) else model_name
        ax.plot(curve["fpr"], curve["tpr"], label=label)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Model ROC Comparison")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path / "roc_comparison.png", dpi=180)
    plt.close(fig)


def save_model_comparison_plot(model_metrics: pd.DataFrame, output_dir: str | Path) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    plot_df = model_metrics[["model", *metrics]].copy()
    plot_df = plot_df.sort_values("f1", ascending=False)

    x = np.arange(len(plot_df))
    width = 0.15
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, metric in enumerate(metrics):
        offset = (i - (len(metrics) - 1) / 2) * width
        ax.bar(x + offset, plot_df[metric], width=width, label=metric.upper())

    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["model"], rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison Across Evaluation Metrics")
    ax.legend(ncol=3, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path / "model_comparison.png", dpi=180)
    plt.close(fig)
