from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aiqtdrm.quantum import compute_quantum_risk_score, crypto_exposure_score, quantum_risk_label  # noqa: E402

app = Flask(__name__)
bundle = None


def _load_bundle() -> dict:
    artifact = ROOT / "artifacts" / "model_bundle.joblib"
    if not artifact.exists():
        raise FileNotFoundError(
            f"Missing artifact: {artifact}. Run scripts/train_research_pipeline.py first."
        )
    return joblib.load(artifact)


@app.route("/health", methods=["GET"])
def health() -> tuple[str, int]:
    return "ok", 200


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True)
    features = payload.get("features")
    encryption = payload.get("encryption", "RSA")
    key_size = int(payload.get("key_size", 2048))
    pqc_maturity = float(payload.get("pqc_maturity", 0.35))
    anomaly_score = float(payload.get("anomaly_score", 0.0))

    if features is None:
        return jsonify({"error": "payload must include 'features' object"}), 400

    row_df = pd.DataFrame([features])
    x = bundle["preprocessor"].transform(row_df)
    model = bundle["model"]
    if hasattr(model, "predict_proba"):
        intrusion_prob = float(model.predict_proba(x)[0, 1])
    else:
        intrusion_prob = float(model.predict(x)[0])

    q_score = compute_quantum_risk_score(
        intrusion_probability=intrusion_prob,
        anomaly_score=anomaly_score,
        crypto_exposure=crypto_exposure_score(encryption, key_size),
        pqc_maturity=pqc_maturity,
    )
    return jsonify(
        {
            "intrusion_probability": intrusion_prob,
            "predicted_label": int(intrusion_prob >= 0.5),
            "quantum_risk_score": q_score,
            "risk_label": quantum_risk_label(q_score),
        }
    )


if __name__ == "__main__":
    bundle = _load_bundle()
    app.run(host="0.0.0.0", port=8080, debug=False)
