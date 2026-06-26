from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


@dataclass
class QuantumRiskConfig:
    w_intrusion: float = 0.30
    w_anomaly: float = 0.20
    w_crypto_exposure: float = 0.25
    w_migration_gap: float = 0.15
    w_horizon_urgency: float = 0.10

    def normalized(self) -> "QuantumRiskConfig":
        total = (
            self.w_intrusion
            + self.w_anomaly
            + self.w_crypto_exposure
            + self.w_migration_gap
            + self.w_horizon_urgency
        )
        if total <= 0:
            raise ValueError("Quantum risk weights must sum to a positive value.")
        return QuantumRiskConfig(
            w_intrusion=self.w_intrusion / total,
            w_anomaly=self.w_anomaly / total,
            w_crypto_exposure=self.w_crypto_exposure / total,
            w_migration_gap=self.w_migration_gap / total,
            w_horizon_urgency=self.w_horizon_urgency / total,
        )


def crypto_exposure_score(algorithm: str, key_size: int) -> float:
    algo = algorithm.strip().upper()
    if algo in {"RSA", "DH", "DSA"}:
        if key_size < 2048:
            return 0.95
        if key_size < 3072:
            return 0.75
        return 0.55
    if algo == "ECC":
        if key_size < 224:
            return 0.70
        if key_size < 256:
            return 0.60
        return 0.45
    if algo in {"PQC", "CRYSTALS-KYBER", "KYBER", "DILITHIUM"}:
        return 0.15
    return 0.50


def quantum_horizon_urgency(target_qday_year: int, current_year: int | None = None) -> float:
    if current_year is None:
        current_year = datetime.now().year
    years_to_qday = max(0, target_qday_year - current_year)
    # Logistic urgency: grows sharply when projected Q-day is near.
    return float(1 / (1 + np.exp(0.9 * (years_to_qday - 5))))


def compute_quantum_risk_score(
    intrusion_probability: float,
    anomaly_score: float,
    crypto_exposure: float,
    pqc_maturity: float,
    target_qday_year: int = 2032,
    config: QuantumRiskConfig = QuantumRiskConfig(),
) -> float:
    cfg = config.normalized()
    migration_gap = float(np.clip(1.0 - pqc_maturity, 0.0, 1.0))
    urgency = quantum_horizon_urgency(target_qday_year)

    score = (
        cfg.w_intrusion * float(np.clip(intrusion_probability, 0.0, 1.0))
        + cfg.w_anomaly * float(np.clip(anomaly_score, 0.0, 1.0))
        + cfg.w_crypto_exposure * float(np.clip(crypto_exposure, 0.0, 1.0))
        + cfg.w_migration_gap * migration_gap
        + cfg.w_horizon_urgency * urgency
    )
    return float(np.clip(score, 0.0, 1.0))


def quantum_risk_label(score: float) -> str:
    if score >= 0.80:
        return "CRITICAL"
    if score >= 0.60:
        return "HIGH"
    if score >= 0.35:
        return "MEDIUM"
    return "LOW"


class HybridQuantumClassifier:
    """
    Hybrid classifier:
    - Projects features into low-dimensional latent space
    - Tries Qiskit QSVC when available
    - Falls back to logistic regression while keeping the same API
    """

    def __init__(self, n_qubits: int = 4, random_state: int = 42):
        self.n_qubits = n_qubits
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.reducer = PCA(n_components=n_qubits, random_state=random_state)
        self.model = None
        self.backend = "uninitialized"

    def _project(self, x: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            x_scaled = self.scaler.fit_transform(x)
            return self.reducer.fit_transform(x_scaled)
        x_scaled = self.scaler.transform(x)
        return self.reducer.transform(x_scaled)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "HybridQuantumClassifier":
        x_proj = self._project(x, fit=True)
        try:
            from qiskit.circuit.library import ZZFeatureMap
            from qiskit_machine_learning.algorithms import QSVC
            from qiskit_machine_learning.kernels import FidelityQuantumKernel

            feature_map = ZZFeatureMap(feature_dimension=self.n_qubits, reps=2, entanglement="linear")
            quantum_kernel = FidelityQuantumKernel(feature_map=feature_map)
            model = QSVC(quantum_kernel=quantum_kernel)
            model.fit(x_proj, y)
            self.model = model
            self.backend = "qiskit-qsvc"
        except Exception:
            model = LogisticRegression(
                max_iter=500,
                class_weight="balanced",
                random_state=self.random_state,
            )
            model.fit(x_proj, y)
            self.model = model
            self.backend = "classical-fallback"
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("HybridQuantumClassifier is not fitted.")
        x_proj = self._project(x, fit=False)
        return self.model.predict(x_proj)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("HybridQuantumClassifier is not fitted.")
        x_proj = self._project(x, fit=False)
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(x_proj)
        if hasattr(self.model, "decision_function"):
            decision = self.model.decision_function(x_proj)
            if decision.ndim > 1:
                decision = decision[:, 0]
            p1 = 1.0 / (1.0 + np.exp(-decision))
            p0 = 1.0 - p1
            return np.column_stack([p0, p1])
        pred = self.model.predict(x_proj).astype(float)
        return np.column_stack([1.0 - pred, pred])
