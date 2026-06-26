# IEEE Paper Blueprint

## Title
AI-Assisted Quantum Threat Detection and Risk Modeling for Post-Quantum Cybersecurity

## Abstract
- Problem: Conventional IDS pipelines do not jointly account for imminent quantum-era cryptographic exposure.
- Method: A multi-model intrusion detection benchmark on NSL-KDD integrated with anomaly-driven zero-day detection and a quantum risk score.
- Results: Report best binary detection metrics and show improved risk prioritization using cyber + cryptographic + migration factors.
- Contribution: Real-time deployable framework and explainable security analytics for post-quantum transition planning.

## I. Introduction
- Motivation: Post-quantum migration urgency and SOC decision overload.
- Gap: Existing IDS research optimizes accuracy but ignores cryptographic quantum exposure.
- Objective: Unified cyber intrusion + quantum readiness risk model.
- Paper contributions summary (bullet list).

## II. Related Work
- Classical IDS models (RF/SVM/NN/Boosting).
- Imbalanced intrusion datasets and oversampling methods.
- Explainable AI in cybersecurity.
- Quantum ML and PQC risk literature.
- Distinction from prior work.

## III. Problem Formulation
- Binary intrusion detection objective.
- Zero-day anomaly objective.
- Quantum risk objective.
- Formal definition of hybrid score:
  - `QRS = w1*P(intrusion) + w2*Anomaly + w3*CryptoExposure + w4*(1-PQC_Maturity) + w5*Urgency`

## IV. Proposed Framework
- Data processing pipeline (encoding, normalization, feature selection, SMOTE).
- Model benchmark design (RF, SVM, MLP, XGBoost, LightGBM, optional HybridQuantum-QSVC).
- Explainability layer (feature importance, SHAP).
- Zero-day layer (Isolation Forest + LOF + optional Autoencoder).
- Quantum risk scoring layer.
- Real-time system architecture (batch train + streaming inference + dashboard/API).

## V. Experimental Setup
- Dataset details: NSL-KDD training/test protocol.
- Environment and reproducibility details.
- Metrics: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix.
- Hyperparameter search strategy and runtime constraints.

## VI. Results and Analysis
- Model comparison table.
- ROC comparison figure.
- Confusion matrix of best model.
- Explainability plots and interpretation.
- Quantum risk distribution and SOC prioritization case study.
- Ablation study:
  - without SMOTE
  - without feature selection
  - without anomaly branch
  - without quantum risk layer

## VII. Novelty and Contributions
- Joint cyber + post-quantum risk fusion.
- Real-time and explainable architecture.
- Zero-day integration with conventional IDS.
- Practical migration-readiness quantification.

## VIII. Threats to Validity
- Dataset age and representativeness.
- Label limitations for modern traffic.
- Simulated real-time stream vs production network telemetry.
- Dependence on PQC maturity assumptions.

## IX. Conclusion and Future Scope
- Summarize empirical performance and operational utility.
- Future work:
  - Transformer-based sequence IDS
  - Federated SOC learning
  - Live packet-level deployment
  - Quantum kernel acceleration on hardware backends

## Suggested Figures
1. End-to-end architecture diagram
2. Class distribution before/after SMOTE
3. Model ROC comparison
4. Best model confusion matrix
5. Top feature importance / SHAP summary
6. Quantum risk score distribution
7. Real-time dashboard snapshot
