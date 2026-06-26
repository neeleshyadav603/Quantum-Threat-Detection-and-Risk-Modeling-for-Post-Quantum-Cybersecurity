from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aiqtdrm.data import dataset_profile, load_nsl_kdd  # noqa: E402
from aiqtdrm.evaluation import (  # noqa: E402
    compare_model_curves,
    evaluate_binary_model,
    positive_proba,
    save_model_comparison_plot,
)
from aiqtdrm.explainability import (  # noqa: E402
    maybe_run_shap,
    model_feature_importance,
    save_feature_importance_plot,
)
from aiqtdrm.models import (  # noqa: E402
    autoencoder_anomaly_score,
    autoencoder_reconstruction_error,
    build_classical_models,
    maybe_train_autoencoder,
    maybe_add_advanced_models,
    normalized_anomaly_score,
    raw_anomaly_score,
    train_isolation_forest,
    train_lof,
)
from aiqtdrm.preprocessing import PreprocessingConfig, ResearchPreprocessor  # noqa: E402
from aiqtdrm.quantum import (  # noqa: E402
    HybridQuantumClassifier,
    compute_quantum_risk_score,
    crypto_exposure_score,
    quantum_risk_label,
)
from aiqtdrm.reviewer import (  # noqa: E402
    ReviewerRunConfig,
    collect_reproducibility_info,
    combined_normalized_anomaly_score,
    evaluate_zero_day_anomaly_models,
    fit_model_with_guardrails,
    make_confusion_matrix_metrics,
    run_qrs_sensitivity,
    run_qrs_validation,
    run_hyperparameter_tuning,
    run_stratified_cross_validation,
    write_reviewer_reports,
)


def _subset_for_heavy_models(
    x: np.ndarray,
    y: np.ndarray,
    max_rows: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(y) <= max_rows:
        return x, y
    idx = np.arange(len(y))
    sampled, _, y_sampled, _ = train_test_split(
        idx,
        y,
        train_size=max_rows,
        stratify=y,
        random_state=random_state,
    )
    return x[sampled], y_sampled


def _fit_model_with_guardrails(
    model_name: str,
    model: Any,
    x_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
) -> Any:
    if model_name.startswith("SVM"):
        x_sub, y_sub = _subset_for_heavy_models(x_train, y_train, max_rows=30000, random_state=random_state)
        model.fit(x_sub, y_sub)
        return model
    if model_name.startswith("NeuralNetwork") or model_name.startswith("HybridQuantum"):
        x_sub, y_sub = _subset_for_heavy_models(x_train, y_train, max_rows=45000, random_state=random_state)
        model.fit(x_sub, y_sub)
        return model
    model.fit(x_train, y_train)
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Research-grade AIQTDRM training pipeline.")
    parser.add_argument("--train", type=str, default="KDDTrain+.txt", help="Path to NSL-KDD train file.")
    parser.add_argument("--test", type=str, default="KDDTest+.txt", help="Path to NSL-KDD test file.")
    parser.add_argument("--target-mode", type=str, default="binary", choices=["binary", "family"])
    parser.add_argument("--select-k", type=int, default=120, help="Top-k features after one-hot encoding.")
    parser.add_argument("--disable-smote", action="store_true", help="Disable SMOTE balancing.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=0,
        help="Optional cap for quick experiments. 0 means full training data.",
    )
    parser.add_argument("--reports-dir", type=str, default="reports")
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    parser.add_argument("--with-hybrid-quantum", action="store_true")
    parser.add_argument("--cv-folds", type=int, default=5, help="Stratified CV folds for reviewer report.")
    parser.add_argument(
        "--anomaly-threshold-quantile",
        type=float,
        default=0.95,
        help="Train-normal anomaly score quantile used for zero-day detection thresholds.",
    )
    parser.add_argument(
        "--svm-train-cap",
        type=int,
        default=30000,
        help="Deterministic stratified training cap for expensive SVM fits. 0 disables the cap.",
    )
    parser.add_argument(
        "--mlp-train-cap",
        type=int,
        default=45000,
        help="Deterministic stratified training cap for expensive MLP fits. 0 disables the cap.",
    )
    parser.add_argument(
        "--reuse-existing-cv",
        action="store_true",
        help="Reuse existing reviewer CV CSV files if they are present.",
    )
    parser.add_argument(
        "--reuse-existing-tuning",
        action="store_true",
        help="Reuse existing hyperparameter tuning CSV if it is present.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reports_dir = ROOT / args.reports_dir
    artifacts_dir = ROOT / args.artifacts_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df = load_nsl_kdd(args.train, args.test, target_mode=args.target_mode)
    profile = dataset_profile(train_df, test_df)
    print(f"Train rows: {profile.train_rows}, Test rows: {profile.test_rows}")
    print(f"Train class distribution: {profile.train_class_distribution}")
    print(f"Test class distribution: {profile.test_class_distribution}")

    x_train_df = train_df.drop(columns=["label", "target", "difficulty"])
    x_test_df = test_df.drop(columns=["label", "target", "difficulty"])
    y_train = train_df["target"].to_numpy()
    y_test = test_df["target"].to_numpy()

    if args.max_train_rows > 0 and args.max_train_rows < len(train_df):
        sampled_idx, _, _, _ = train_test_split(
            np.arange(len(train_df)),
            y_train,
            train_size=args.max_train_rows,
            stratify=y_train,
            random_state=args.seed,
        )
        x_train_df = x_train_df.iloc[sampled_idx].reset_index(drop=True)
        y_train = y_train[sampled_idx]
        train_target = pd.Series(y_train)
    else:
        train_target = train_df["target"]

    if args.target_mode != "binary":
        raise ValueError("This script currently benchmarks binary models. Use --target-mode binary.")

    reviewer_cfg = ReviewerRunConfig(
        select_k_features=args.select_k,
        use_smote=not args.disable_smote,
        random_state=args.seed,
        cv_folds=args.cv_folds,
        anomaly_threshold_quantile=args.anomaly_threshold_quantile,
        svm_train_cap=args.svm_train_cap,
        mlp_train_cap=args.mlp_train_cap,
    )
    print(f"Running {args.cv_folds}-fold stratified cross-validation for reviewer report.")
    cv_result_path = reports_dir / "cross_validation_results.csv"
    cv_summary_path = reports_dir / "cv_summary.csv"
    significance_path = reports_dir / "statistical_significance.csv"
    if args.reuse_existing_cv and cv_result_path.exists() and cv_summary_path.exists() and significance_path.exists():
        print("Reusing existing reviewer cross-validation reports.")
        cv_results = pd.read_csv(cv_result_path)
        cv_summary = pd.read_csv(cv_summary_path)
        significance_df = pd.read_csv(significance_path)
        missing_reviewer_models = []
    else:
        cv_results, cv_summary, significance_df, missing_reviewer_models = run_stratified_cross_validation(
            x_df=x_train_df,
            y=np.asarray(y_train),
            output_dir=reports_dir,
            config=reviewer_cfg,
        )
    gc.collect()
    if missing_reviewer_models:
        print(f"Reviewer model(s) unavailable: {missing_reviewer_models}")

    tuning_path = reports_dir / "hyperparameter_tuning_results.csv"
    if args.reuse_existing_tuning and tuning_path.exists():
        print("Reusing existing hyperparameter tuning report.")
        hyperparameter_tuning_df = pd.read_csv(tuning_path)
    else:
        print("Running bounded hyperparameter tuning report.")
        hyperparameter_tuning_df = run_hyperparameter_tuning(
            x_df=x_train_df,
            y=np.asarray(y_train),
            output_dir=reports_dir,
            config=reviewer_cfg,
        )
    gc.collect()

    pre_cfg = PreprocessingConfig(
        select_k_features=args.select_k,
        use_smote=not args.disable_smote,
        random_state=args.seed,
    )
    preprocessor = ResearchPreprocessor(pre_cfg)
    x_train_balanced, y_train_balanced = preprocessor.fit_transform_train(x_train_df, train_target)
    x_test_processed = preprocessor.transform(x_test_df)
    x_train_processed = preprocessor.transform(x_train_df)  # unbalanced, for anomaly baseline.

    models = maybe_add_advanced_models(build_classical_models(random_state=args.seed), random_state=args.seed)
    if args.with_hybrid_quantum:
        models["HybridQuantum-QSVC"] = HybridQuantumClassifier(n_qubits=4, random_state=args.seed)

    metrics_rows: list[dict[str, float]] = []
    curves: dict[str, dict[str, np.ndarray]] = {}
    trained_models: dict[str, Any] = {}
    prediction_rows: dict[str, dict[str, np.ndarray]] = {}

    for model_name, model in models.items():
        print(f"Training: {model_name}")
        fitted, train_rows_used = fit_model_with_guardrails(
            model_name=model_name,
            model=model,
            x_train=x_train_balanced,
            y_train=y_train_balanced,
            random_state=args.seed,
            svm_train_cap=args.svm_train_cap,
            mlp_train_cap=args.mlp_train_cap,
        )
        metrics, curve = evaluate_binary_model(
            model=fitted,
            x_test=x_test_processed,
            y_test=y_test,
            model_name=model_name,
            output_dir=reports_dir / "plots",
        )
        metrics_rows.append(metrics)
        curves[model_name] = curve
        trained_models[model_name] = fitted
        prediction_rows[model_name] = {
            "y_pred": np.asarray(fitted.predict(x_test_processed)).ravel(),
            "y_prob": positive_proba(fitted, x_test_processed),
        }
        print(
            f"{model_name}: "
            f"acc={metrics['accuracy']:.4f}, prec={metrics['precision']:.4f}, "
            f"rec={metrics['recall']:.4f}, f1={metrics['f1']:.4f}, "
            f"auc={metrics['roc_auc']:.4f}, train_rows_used={train_rows_used}"
        )

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df = metrics_df.sort_values(["f1", "roc_auc", "recall"], ascending=False).reset_index(drop=True)
    metrics_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    compare_model_curves(curves, metrics_df, output_dir=reports_dir / "plots")
    save_model_comparison_plot(metrics_df, output_dir=reports_dir / "plots")
    confusion_metrics_df = make_confusion_matrix_metrics(
        prediction_rows,
        y_true=y_test,
        output_dir=reports_dir,
    )

    best_model_name = str(metrics_df.iloc[0]["model"])
    best_model = trained_models[best_model_name]
    print(f"Best model selected: {best_model_name}")

    # Anomaly detection branch for zero-day support.
    normal_idx = np.where(y_train == 0)[0]
    x_normal = x_train_processed[normal_idx]
    iso_model = train_isolation_forest(x_normal, random_state=args.seed)
    lof_model = train_lof(x_normal)
    ae_model = maybe_train_autoencoder(x_normal)

    anomaly_score, anomaly_component_scores = combined_normalized_anomaly_score(
        iso_model=iso_model,
        lof_model=lof_model,
        autoencoder_model=ae_model,
        x_train_normal=x_normal,
        x_eval=x_test_processed,
    )
    zero_day_results_df, anomaly_stats_df, zero_day_labels = evaluate_zero_day_anomaly_models(
        iso_model=iso_model,
        lof_model=lof_model,
        autoencoder_model=ae_model,
        x_train_normal=x_normal,
        x_test=x_test_processed,
        train_labels=train_df["label"],
        test_labels=test_df["label"],
        output_dir=reports_dir,
        threshold_quantile=args.anomaly_threshold_quantile,
    )

    # Quantum risk report for each test event.
    intrusion_prob = positive_proba(best_model, x_test_processed)

    crypto_score = crypto_exposure_score("RSA", 2048)
    q_scores = [
        compute_quantum_risk_score(
            intrusion_probability=float(ip),
            anomaly_score=float(a),
            crypto_exposure=crypto_score,
            pqc_maturity=0.35,
            target_qday_year=2032,
        )
        for ip, a in zip(intrusion_prob, anomaly_score)
    ]
    q_labels = [quantum_risk_label(s) for s in q_scores]
    risk_df = pd.DataFrame(
        {
            "true_label": y_test,
            "intrusion_probability": intrusion_prob,
            "anomaly_score": anomaly_score,
            "quantum_risk_score": q_scores,
            "quantum_risk_label": q_labels,
        }
    )
    risk_df.to_csv(reports_dir / "quantum_risk_report.csv", index=False)
    qrs_sensitivity_df = run_qrs_sensitivity(
        intrusion_probability=intrusion_prob,
        anomaly_score=anomaly_score,
        output_dir=reports_dir,
        crypto_exposure=crypto_score,
        pqc_maturity=0.35,
        target_qday_year=2032,
    )
    qrs_validation_df = run_qrs_validation(risk_df, output_dir=reports_dir)

    # Explainability.
    importance_df = model_feature_importance(
        best_model,
        preprocessor.selected_feature_names_,
        x_eval=x_test_processed,
        y_eval=y_test,
    )
    importance_df.to_csv(reports_dir / "feature_importance.csv", index=False)
    save_feature_importance_plot(importance_df, output_dir=reports_dir / "plots", model_name=best_model_name)
    shap_ok = maybe_run_shap(
        best_model,
        x_background=x_train_balanced,
        x_explain=x_test_processed,
        feature_names=preprocessor.selected_feature_names_,
        output_dir=reports_dir / "plots",
        model_name=best_model_name,
    )

    anomaly_reference_scores = {
        "IsolationForest": raw_anomaly_score(iso_model, x_normal),
        "LOF": raw_anomaly_score(lof_model, x_normal),
    }
    if ae_model is not None:
        anomaly_reference_scores["Autoencoder"] = autoencoder_reconstruction_error(ae_model, x_normal)

    reproducibility_info = collect_reproducibility_info(
        root=ROOT,
        args=args,
        profile=profile,
        output_dir=reports_dir,
    )

    artifact_bundle = {
        "model": best_model,
        "best_model_name": best_model_name,
        "preprocessor": preprocessor,
        "selected_feature_names": preprocessor.selected_feature_names_,
        "raw_feature_columns": x_train_df.columns.tolist(),
        "metrics_table": metrics_df,
        "anomaly_model": iso_model,
        "anomaly_models": {
            "IsolationForest": iso_model,
            "LOF": lof_model,
            "Autoencoder": ae_model,
        },
        "anomaly_reference_scores": anomaly_reference_scores,
        "anomaly_component_scores": anomaly_component_scores,
        "autoencoder_available": ae_model is not None,
        "smote_used": preprocessor.smote_used,
        "shap_generated": shap_ok,
    }
    joblib.dump(artifact_bundle, artifacts_dir / "model_bundle.joblib")

    summary = {
        "best_model": best_model_name,
        "metrics": metrics_df.to_dict(orient="records"),
        "cross_validation": cv_summary.to_dict(orient="records"),
        "confusion_matrix_metrics": confusion_metrics_df.to_dict(orient="records"),
        "zero_day_results": zero_day_results_df.to_dict(orient="records"),
        "qrs_validation": qrs_validation_df.to_dict(orient="records"),
        "hyperparameter_tuning": hyperparameter_tuning_df.to_dict(orient="records"),
        "smote_used": preprocessor.smote_used,
        "feature_count_after_selection": len(preprocessor.selected_feature_names_),
        "shap_generated": bool(shap_ok),
        "zero_day_attack_labels": zero_day_labels,
        "missing_reviewer_models": missing_reviewer_models,
    }
    with open(reports_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    write_reviewer_reports(
        output_dir=reports_dir,
        profile=profile,
        model_metrics=metrics_df,
        cv_summary=cv_summary,
        confusion_metrics=confusion_metrics_df,
        zero_day_results=zero_day_results_df,
        anomaly_stats=anomaly_stats_df,
        qrs_sensitivity=qrs_sensitivity_df,
        qrs_validation=qrs_validation_df,
        significance=significance_df,
        zero_day_labels=zero_day_labels,
        shap_generated=bool(shap_ok),
        missing_advanced_models=missing_reviewer_models,
        repro_info=reproducibility_info,
    )

    print("Training pipeline complete.")
    print(f"Model bundle: {artifacts_dir / 'model_bundle.joblib'}")
    print(f"Reports: {reports_dir}")


if __name__ == "__main__":
    main()
