"""
AI-Assisted Quantum Threat Detection and Risk Modeling (AIQTDRM).

This package provides:
- NSL-KDD loading and preprocessing
- Classical + advanced model benchmarking
- Explainability utilities
- Quantum-inspired and hybrid quantum risk components
- Real-time simulation helpers
"""

from .data import NSL_KDD_COLUMNS, load_nsl_kdd
from .quantum import QuantumRiskConfig, compute_quantum_risk_score, quantum_risk_label

__all__ = [
    "NSL_KDD_COLUMNS",
    "load_nsl_kdd",
    "QuantumRiskConfig",
    "compute_quantum_risk_score",
    "quantum_risk_label",
]
