from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

try:
    from fastapi import FastAPI
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Install optional dependency `fastapi` to run the API.") from exc


ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "models" / "pr_delay_risk_model.json"
SCORED_PATH = ROOT / "data" / "gold" / "dx_scored_events.csv"

app = FastAPI(title="DX Insights ML API")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/model/pr-delay")
def pr_delay_model() -> dict:
    return json.loads(MODEL_PATH.read_text(encoding="utf-8"))


@app.get("/events/high-risk")
def high_risk_events(limit: int = 10) -> list[dict]:
    limit = max(1, min(limit, 50))
    df = pd.read_csv(SCORED_PATH)
    rows = df.sort_values(["pr_delay_risk_score", "ci_failure_risk_score"], ascending=False).head(limit)
    return rows.to_dict(orient="records")
