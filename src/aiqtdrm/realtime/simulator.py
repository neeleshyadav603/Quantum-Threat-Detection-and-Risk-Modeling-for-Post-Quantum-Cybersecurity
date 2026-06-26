from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import time
from typing import Generator

import numpy as np
import pandas as pd

from ..models import normalized_anomaly_score
from ..quantum import compute_quantum_risk_score, crypto_exposure_score, quantum_risk_label


@dataclass
class LivePrediction:
    timestamp: str
    intrusion_probability: float
    anomaly_score: float
    quantum_risk_score: float
    risk_label: str
    predicted_label: int
    true_label: int | None = None


def traffic_stream(
    x_df: pd.DataFrame,
    y: pd.Series | None = None,
    interval_seconds: float = 0.3,
    max_events: int = 200,
) -> Generator[tuple[pd.DataFrame, int | None], None, None]:
    limit = min(max_events, len(x_df))
    for i in range(limit):
        row = x_df.iloc[[i]]
        true_val = int(y.iloc[i]) if y is not None else None
        yield row, true_val
        time.sleep(interval_seconds)


def score_live_event(
    row_df: pd.DataFrame,
    model_bundle: dict,
    pqc_maturity: float = 0.35,
    encryption: str = "RSA",
    key_size: int = 2048,
) -> LivePrediction:
    preprocessor = model_bundle["preprocessor"]
    model = model_bundle["model"]
    anomaly_model = model_bundle.get("anomaly_model")
    x = preprocessor.transform(row_df)

    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(x)[0, 1])
    else:
        pred = int(model.predict(x)[0])
        prob = float(pred)

    anomaly_score = 0.0
    if anomaly_model is not None:
        reference_scores = model_bundle.get("anomaly_reference_scores", {}).get("IsolationForest")
        anomaly_score = float(normalized_anomaly_score(anomaly_model, x, reference_scores=reference_scores)[0])

    crypto_score = float(crypto_exposure_score(encryption, key_size))
    q_score = compute_quantum_risk_score(
        intrusion_probability=prob,
        anomaly_score=anomaly_score,
        crypto_exposure=crypto_score,
        pqc_maturity=pqc_maturity,
    )
    pred_label = int(prob >= 0.5)
    return LivePrediction(
        timestamp=datetime.utcnow().isoformat(timespec="seconds"),
        intrusion_probability=prob,
        anomaly_score=anomaly_score,
        quantum_risk_score=q_score,
        risk_label=quantum_risk_label(q_score),
        predicted_label=pred_label,
    )


def to_frame(events: list[LivePrediction]) -> pd.DataFrame:
    if not events:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "intrusion_probability",
                "anomaly_score",
                "quantum_risk_score",
                "risk_label",
                "predicted_label",
                "true_label",
            ]
        )
    return pd.DataFrame([e.__dict__ for e in events])
