# AI-Assisted Quantum Threat Detection and Risk Modeling for Post-Quantum Cybersecurity

This repository provides a research-grade implementation for:
- NSL-KDD intrusion detection with class balancing and feature engineering
- Multi-model benchmarking (Random Forest, SVM, MLP, XGBoost, LightGBM, optional hybrid quantum)
- Explainability (feature importance + SHAP where available)
- Quantum risk scoring with cyber + cryptographic + migration readiness factors
- Real-time simulation via Streamlit and deployment-ready Flask API

## Project Structure

```text
Cyber/
├─ KDDTrain+.txt
├─ KDDTest+.txt
├─ src/aiqtdrm/
│  ├─ data.py
│  ├─ preprocessing.py
│  ├─ evaluation.py
│  ├─ explainability.py
│  ├─ quantum.py
│  ├─ models/
│  └─ realtime/
├─ scripts/
│  ├─ train_research_pipeline.py
│  ├─ streamlit_dashboard.py
│  └─ flask_api.py
├─ artifacts/
└─ reports/
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train + Benchmark

```bash
python scripts/train_research_pipeline.py --train KDDTrain+.txt --test KDDTest+.txt --target-mode binary --select-k 120 --with-hybrid-quantum
```

Outputs:
- `reports/model_comparison.csv`
- `reports/quantum_risk_report.csv`
- `reports/feature_importance.csv`
- `reports/plots/*.png`
- `reports/training_summary.json`
- `artifacts/model_bundle.joblib`

## Real-Time Dashboard (Streamlit)

```bash
streamlit run scripts/streamlit_dashboard.py
```

## Real-Time API (Flask)

```bash
python scripts/flask_api.py
```

Sample request:

```bash
curl -X POST http://localhost:8080/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"features\": {\"duration\": 0, \"protocol_type\": \"tcp\", \"service\": \"http\", \"flag\": \"SF\", \"src_bytes\": 232, \"dst_bytes\": 8153, \"land\": 0, \"wrong_fragment\": 0, \"urgent\": 0, \"hot\": 0, \"num_failed_logins\": 0, \"logged_in\": 1, \"num_compromised\": 0, \"root_shell\": 0, \"su_attempted\": 0, \"num_root\": 0, \"num_file_creations\": 0, \"num_shells\": 0, \"num_access_files\": 0, \"num_outbound_cmds\": 0, \"is_host_login\": 0, \"is_guest_login\": 0, \"count\": 5, \"srv_count\": 5, \"serror_rate\": 0.2, \"srv_serror_rate\": 0.2, \"rerror_rate\": 0.0, \"srv_rerror_rate\": 0.0, \"same_srv_rate\": 1.0, \"diff_srv_rate\": 0.0, \"srv_diff_host_rate\": 0.0, \"dst_host_count\": 30, \"dst_host_srv_count\": 255, \"dst_host_same_srv_rate\": 1.0, \"dst_host_diff_srv_rate\": 0.0, \"dst_host_same_src_port_rate\": 0.03, \"dst_host_srv_diff_host_rate\": 0.04, \"dst_host_serror_rate\": 0.03, \"dst_host_srv_serror_rate\": 0.01, \"dst_host_rerror_rate\": 0.0, \"dst_host_srv_rerror_rate\": 0.01}, \"encryption\": \"RSA\", \"key_size\": 2048, \"pqc_maturity\": 0.35}"
```

## Quantum Risk Score (QRS)

The score integrates cyber and post-quantum factors:

```text
QRS = w1*P(intrusion) + w2*Anomaly + w3*CryptoExposure + w4*(1 - PQC_Maturity) + w5*QuantumHorizonUrgency
```

with normalized weights:
- `w1=0.30`
- `w2=0.20`
- `w3=0.25`
- `w4=0.15`
- `w5=0.10`

## Innovation Hooks for Publication

- Hybrid cyber + quantum risk modeling (not only attack detection)
- Zero-day aware layer using unsupervised anomaly models (Isolation Forest + LOF + optional Autoencoder)
- Explainability-driven prioritization for SOC analysts
- Real-time architecture (batch training + streaming inference + risk scoring)
- Optional hybrid quantum classifier path via Qiskit QSVC

## Notes

- `XGBoost`, `LightGBM`, `SHAP`, and `Qiskit` are optional and activated automatically if installed.
- The pipeline remains runnable even when optional packages are unavailable.
