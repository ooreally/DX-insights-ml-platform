from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]


REQUIRED_FILES = [
    "data/raw/engineering_telemetry.csv",
    "data/bronze/telemetry_events.csv",
    "data/silver/dx_events_clean.csv",
    "data/gold/dx_model_features.csv",
    "data/gold/dx_scored_events.csv",
    "data/processed/dx_features.csv",
    "models/pr_delay_risk_model.json",
    "models/ci_failure_risk_model.json",
    "experiments/latest.json",
    "reports/data_quality_report.md",
    "reports/data_catalog.md",
    "reports/architecture.md",
    "reports/model_evaluation.md",
    "reports/model_card.md",
    "reports/governance_checklist.md",
    "reports/interview_defense.md",
    "reports/dx_dashboard.html",
]


def assert_file(path: str) -> None:
    full_path = ROOT / path
    if not full_path.exists():
        raise AssertionError(f"Missing required artifact: {path}")
    if full_path.stat().st_size == 0:
        raise AssertionError(f"Artifact is empty: {path}")


def assert_model(path: str) -> None:
    model = json.loads((ROOT / path).read_text(encoding="utf-8"))
    for key in ["metrics", "features", "coefficients", "top_features", "permutation_importance", "threshold_sweep"]:
        if key not in model:
            raise AssertionError(f"{path} missing key: {key}")
    metrics = model["metrics"]
    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        if metric not in metrics:
            raise AssertionError(f"{path} missing metric: {metric}")
    if not model["threshold_sweep"]:
        raise AssertionError(f"{path} threshold sweep is empty")


def main() -> None:
    for file_path in REQUIRED_FILES:
        assert_file(file_path)

    raw = pd.read_csv(ROOT / "data/raw/engineering_telemetry.csv")
    gold = pd.read_csv(ROOT / "data/gold/dx_model_features.csv")
    scored = pd.read_csv(ROOT / "data/gold/dx_scored_events.csv")

    if len(raw) != 2500:
        raise AssertionError(f"Expected 2,500 raw rows, found {len(raw)}")
    if len(gold) != len(raw):
        raise AssertionError("Gold feature row count does not match raw row count")
    if len(scored) != len(raw):
        raise AssertionError("Scored-event row count does not match raw row count")
    for col in ["pr_delay_risk_score", "ci_failure_risk_score"]:
        if not scored[col].between(0, 1).all():
            raise AssertionError(f"{col} contains values outside [0, 1]")

    assert_model("models/pr_delay_risk_model.json")
    assert_model("models/ci_failure_risk_model.json")
    print("Project verification passed")


if __name__ == "__main__":
    main()
