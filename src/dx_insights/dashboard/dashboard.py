from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

try:
    import streamlit as st
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Install optional dependency `streamlit` to run the dashboard.") from exc


ROOT = Path(__file__).resolve().parents[3]
FEATURE_PATH = ROOT / "data" / "processed" / "dx_features.csv"
PR_MODEL_PATH = ROOT / "models" / "pr_delay_risk_model.json"
CI_MODEL_PATH = ROOT / "models" / "ci_failure_risk_model.json"


st.set_page_config(page_title="DX Insights", layout="wide")
st.title("DX Insights ML Platform")

df = pd.read_csv(FEATURE_PATH)
pr_model = json.loads(PR_MODEL_PATH.read_text(encoding="utf-8"))
ci_model = json.loads(CI_MODEL_PATH.read_text(encoding="utf-8"))

metric_cols = st.columns(4)
metric_cols[0].metric("Events", f"{len(df):,}")
metric_cols[1].metric("PR delay rate", f"{df['pr_delay_risk'].mean():.1%}")
metric_cols[2].metric("CI failure rate", f"{df['ci_failed'].mean():.1%}")
metric_cols[3].metric("AI-assisted changes", f"{df['ai_assisted'].mean():.1%}")

st.subheader("Model Metrics")
st.json({"pr_delay_risk": pr_model["metrics"], "ci_failure_risk": ci_model["metrics"]})

st.subheader("Top PR Delay Drivers")
st.dataframe(pd.DataFrame(pr_model["top_features"]))

st.subheader("Top CI Failure Drivers")
st.dataframe(pd.DataFrame(ci_model["top_features"]))
