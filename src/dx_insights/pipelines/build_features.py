from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
RAW_PATH = ROOT / "data" / "raw" / "engineering_telemetry.csv"
BRONZE_DIR = ROOT / "data" / "bronze"
SILVER_DIR = ROOT / "data" / "silver"
GOLD_DIR = ROOT / "data" / "gold"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"


REQUIRED_COLUMNS = {
    "event_id",
    "team",
    "repo",
    "change_type",
    "files_changed",
    "lines_added",
    "lines_deleted",
    "author_tenure_months",
    "review_comments",
    "reviewers_requested",
    "prior_failed_builds_30d",
    "open_bugs_linked",
    "dependency_touched",
    "test_files_changed",
    "ai_assisted",
    "day_of_week",
    "ci_failed",
    "cycle_time_hours",
}


def validate_raw(df: pd.DataFrame) -> list[str]:
    issues: list[str] = []
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        issues.append(f"Missing columns: {sorted(missing)}")
    if df["event_id"].duplicated().any():
        issues.append("Duplicate event_id values found")
    numeric_cols = [
        "files_changed",
        "lines_added",
        "lines_deleted",
        "author_tenure_months",
        "review_comments",
        "reviewers_requested",
        "prior_failed_builds_30d",
        "open_bugs_linked",
        "test_files_changed",
        "cycle_time_hours",
    ]
    for col in numeric_cols:
        if df[col].isna().any():
            issues.append(f"Null values found in {col}")
        if (df[col] < 0).any():
            issues.append(f"Negative values found in {col}")
    for col in ["dependency_touched", "ai_assisted", "ci_failed"]:
        if not set(df[col].dropna().unique()).issubset({0, 1}):
            issues.append(f"{col} must be binary")
    return issues


def main() -> None:
    df = pd.read_csv(RAW_PATH, parse_dates=["created_at"])
    issues = validate_raw(df)
    if issues:
        raise ValueError("; ".join(issues))

    BRONZE_DIR.mkdir(parents=True, exist_ok=True)
    SILVER_DIR.mkdir(parents=True, exist_ok=True)
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    bronze = df.copy()
    bronze["ingested_at"] = pd.Timestamp("2026-06-30T00:00:00")
    bronze_path = BRONZE_DIR / "telemetry_events.csv"
    bronze.to_csv(bronze_path, index=False)

    silver = df.copy()
    silver["team"] = silver["team"].str.lower().str.strip()
    silver["repo"] = silver["repo"].str.lower().str.strip()
    silver["change_type"] = silver["change_type"].str.lower().str.strip()
    silver["cycle_time_hours"] = silver["cycle_time_hours"].round(2)
    silver_path = SILVER_DIR / "dx_events_clean.csv"
    silver.to_csv(silver_path, index=False)

    features = silver.copy()
    features["total_lines_changed"] = features["lines_added"] + features["lines_deleted"]
    features["review_load"] = features["review_comments"] * features["reviewers_requested"]
    features["test_coverage_proxy"] = features["test_files_changed"] / np.maximum(features["files_changed"], 1)
    features["is_weekend"] = features["day_of_week"].isin([5, 6]).astype(int)
    features["pr_delay_risk"] = (features["cycle_time_hours"] > 48).astype(int)

    categorical = pd.get_dummies(features[["team", "repo", "change_type"]], prefix=["team", "repo", "change"])
    model_df = pd.concat([features, categorical], axis=1)

    gold_path = GOLD_DIR / "dx_model_features.csv"
    processed_path = PROCESSED_DIR / "dx_features.csv"
    model_df.to_csv(gold_path, index=False)
    model_df.to_csv(processed_path, index=False)

    dq_report = REPORTS_DIR / "data_quality_report.md"
    dq_report.write_text(
        "\n".join(
            [
                "# Data Quality Report",
                "",
                f"- Rows validated: {len(df):,}",
                f"- Columns validated: {len(REQUIRED_COLUMNS)}",
                f"- Bronze dataset: `{bronze_path.relative_to(ROOT)}`",
                f"- Silver dataset: `{silver_path.relative_to(ROOT)}`",
                f"- Gold feature dataset: `{gold_path.relative_to(ROOT)}`",
                "- Duplicate event check: passed",
                "- Required column check: passed",
                "- Numeric non-negative check: passed",
                "- Binary flag check: passed",
                f"- PR delay risk rate: {model_df['pr_delay_risk'].mean():.2%}",
                f"- CI failure rate: {model_df['ci_failed'].mean():.2%}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    catalog = REPORTS_DIR / "data_catalog.md"
    catalog.write_text(
        "\n".join(
            [
                "# Data Catalog",
                "",
                "| Layer | Dataset | Purpose |",
                "| --- | --- | --- |",
                "| Raw | `data/raw/engineering_telemetry.csv` | Synthetic source extract from GitHub/Jira/CI-style systems |",
                "| Bronze | `data/bronze/telemetry_events.csv` | Ingested source events with ingestion timestamp |",
                "| Silver | `data/silver/dx_events_clean.csv` | Validated and standardized engineering telemetry |",
                "| Gold | `data/gold/dx_model_features.csv` | ML-ready feature table for PR-delay and CI-failure models |",
                "",
                "## Gold Feature Highlights",
                "",
                "- `total_lines_changed`: combined code churn proxy",
                "- `review_load`: review discussion and reviewer coordination proxy",
                "- `test_coverage_proxy`: test files changed relative to total files changed",
                "- `pr_delay_risk`: target flag for PR cycle time above 48 hours",
                "- `ci_failed`: target flag for CI failure risk",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Wrote bronze data to {bronze_path}")
    print(f"Wrote silver data to {silver_path}")
    print(f"Wrote gold features to {gold_path}")
    print(f"Wrote compatibility features to {processed_path}")
    print(f"Wrote quality report to {dq_report}")


if __name__ == "__main__":
    main()
