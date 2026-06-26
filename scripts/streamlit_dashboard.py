from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aiqtdrm.data import load_nsl_kdd  # noqa: E402
from aiqtdrm.realtime import score_live_event, to_frame, traffic_stream  # noqa: E402


def _load_bundle(bundle_path: Path) -> dict:
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Artifact not found: {bundle_path}. Run scripts/train_research_pipeline.py first."
        )
    return joblib.load(bundle_path)


def main() -> None:
    st.set_page_config(page_title="AIQTDRM Live Detection", layout="wide")
    st.title("AI-Assisted Quantum Threat Detection Dashboard")
    st.caption("NSL-KDD live simulation with hybrid cyber + quantum risk scoring")

    default_bundle = ROOT / "artifacts" / "model_bundle.joblib"
    bundle_path = Path(st.sidebar.text_input("Model bundle path", str(default_bundle)))
    max_events = st.sidebar.slider("Live events", 10, 300, 80)
    interval_ms = st.sidebar.slider("Refresh delay (ms)", 0, 1000, 100, step=50)
    pqc_maturity = st.sidebar.slider("PQC maturity", 0.0, 1.0, 0.35, step=0.05)
    encryption = st.sidebar.selectbox("Encryption profile", ["RSA", "ECC", "PQC"])
    key_size = st.sidebar.selectbox("Key size", [1024, 2048, 256, 3072, 4096], index=1)

    bundle = _load_bundle(bundle_path)
    train_path = ROOT / "KDDTrain+.txt"
    test_path = ROOT / "KDDTest+.txt"
    _, test_df = load_nsl_kdd(train_path=train_path, test_path=test_path, target_mode="binary")

    x_test = test_df.drop(columns=["label", "target", "difficulty"])
    y_test = test_df["target"]

    if st.button("Start simulation", type="primary"):
        chart_slot = st.empty()
        table_slot = st.empty()
        metric_slot = st.empty()
        events = []
        for row_df, true_label in traffic_stream(
            x_test, y_test, interval_seconds=interval_ms / 1000.0, max_events=max_events
        ):
            event = score_live_event(
                row_df,
                model_bundle=bundle,
                pqc_maturity=pqc_maturity,
                encryption=encryption,
                key_size=int(key_size),
            )
            event.true_label = true_label
            events.append(event)
            live_df = to_frame(events)

            with metric_slot.container():
                st.metric("Latest Quantum Risk Score", f"{event.quantum_risk_score:.3f}", event.risk_label)
            chart_slot.line_chart(live_df[["intrusion_probability", "anomaly_score", "quantum_risk_score"]])
            table_slot.dataframe(live_df.tail(12), use_container_width=True)

    st.info(
        "Use this dashboard after training: "
        "`python scripts/train_research_pipeline.py --train KDDTrain+.txt --test KDDTest+.txt`"
    )


if __name__ == "__main__":
    main()
