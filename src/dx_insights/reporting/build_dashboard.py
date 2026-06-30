from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
SCORED_PATH = ROOT / "data" / "gold" / "dx_scored_events.csv"
PR_MODEL_PATH = ROOT / "models" / "pr_delay_risk_model.json"
CI_MODEL_PATH = ROOT / "models" / "ci_failure_risk_model.json"
REPORT_DIR = ROOT / "reports"


def table(rows: list[dict], columns: list[str]) -> str:
    header = "".join(f"<th>{html.escape(col)}</th>" for col in columns)
    body = []
    for row in rows:
        body.append(
            "<tr>"
            + "".join(f"<td>{html.escape(str(row.get(col, '')))}</td>" for col in columns)
            + "</tr>"
        )
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def main() -> None:
    df = pd.read_csv(SCORED_PATH)
    pr_model = json.loads(PR_MODEL_PATH.read_text(encoding="utf-8"))
    ci_model = json.loads(CI_MODEL_PATH.read_text(encoding="utf-8"))

    high_risk = df.sort_values(["pr_delay_risk_score", "ci_failure_risk_score"], ascending=False).head(12)
    team_summary = (
        df.groupby("team")
        .agg(
            events=("event_id", "count"),
            pr_delay_rate=("pr_delay_risk", "mean"),
            ci_failure_rate=("ci_failed", "mean"),
            avg_pr_delay_score=("pr_delay_risk_score", "mean"),
            avg_ci_failure_score=("ci_failure_risk_score", "mean"),
            ai_assisted_rate=("ai_assisted", "mean"),
        )
        .reset_index()
    )
    for col in [
        "pr_delay_rate",
        "ci_failure_rate",
        "avg_pr_delay_score",
        "avg_ci_failure_score",
        "ai_assisted_rate",
    ]:
        team_summary[col] = team_summary[col].map(lambda value: f"{value:.1%}")

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>DX Insights ML Dashboard</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 32px; color: #1f2937; }}
    h1, h2 {{ margin-bottom: 8px; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, minmax(160px, 1fr)); gap: 12px; margin: 20px 0; }}
    .metric {{ border: 1px solid #d1d5db; border-radius: 6px; padding: 14px; background: #f9fafb; }}
    .label {{ font-size: 12px; color: #6b7280; text-transform: uppercase; letter-spacing: .04em; }}
    .value {{ font-size: 24px; font-weight: 700; margin-top: 6px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 12px 0 28px; font-size: 13px; }}
    th, td {{ border: 1px solid #d1d5db; padding: 8px; text-align: left; }}
    th {{ background: #eef2ff; }}
    code {{ background: #f3f4f6; padding: 2px 4px; border-radius: 4px; }}
  </style>
</head>
<body>
  <h1>DX Insights ML Dashboard</h1>
  <p>Generated from scored synthetic engineering telemetry. The dashboard summarizes developer-experience risk signals and model outputs for interview/demo use.</p>
  <div class="grid">
    <div class="metric"><div class="label">Events</div><div class="value">{len(df):,}</div></div>
    <div class="metric"><div class="label">PR Delay Rate</div><div class="value">{df['pr_delay_risk'].mean():.1%}</div></div>
    <div class="metric"><div class="label">CI Failure Rate</div><div class="value">{df['ci_failed'].mean():.1%}</div></div>
    <div class="metric"><div class="label">AI Assisted</div><div class="value">{df['ai_assisted'].mean():.1%}</div></div>
  </div>
  <h2>Model Metrics</h2>
  {table([
      {"model": "PR delay risk", **pr_model["metrics"]},
      {"model": "CI failure risk", **ci_model["metrics"]},
  ], ["model", "accuracy", "precision", "recall", "f1", "roc_auc"])}
  <h2>Team Summary</h2>
  {table(team_summary.to_dict(orient="records"), list(team_summary.columns))}
  <h2>Highest Risk Events</h2>
  {table(high_risk[[
      "event_id", "team", "repo", "change_type", "pr_delay_risk_score", "ci_failure_risk_score", "ai_assisted"
  ]].to_dict(orient="records"), [
      "event_id", "team", "repo", "change_type", "pr_delay_risk_score", "ci_failure_risk_score", "ai_assisted"
  ])}
</body>
</html>
"""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output = REPORT_DIR / "dx_dashboard.html"
    output.write_text(html_doc, encoding="utf-8")
    print(f"Wrote dashboard to {output}")


if __name__ == "__main__":
    main()

