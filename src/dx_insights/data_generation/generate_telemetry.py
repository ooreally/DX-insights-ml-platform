from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw"


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def main() -> None:
    rng = np.random.default_rng(42)
    n = 2500

    teams = np.array(["core-platform", "data-eng", "payments", "mobile", "risk", "growth"])
    repos = np.array(["api-gateway", "etl-orchestrator", "risk-engine", "mobile-app", "analytics-ui"])
    change_types = np.array(["feature", "bugfix", "refactor", "config", "hotfix"])

    team = rng.choice(teams, n, p=[0.18, 0.22, 0.18, 0.16, 0.16, 0.10])
    repo = rng.choice(repos, n)
    change_type = rng.choice(change_types, n, p=[0.38, 0.28, 0.16, 0.12, 0.06])

    files_changed = rng.poisson(7, n) + 1
    lines_added = rng.gamma(3.2, 42, n).astype(int) + rng.integers(0, 40, n)
    lines_deleted = rng.gamma(2.4, 28, n).astype(int)
    author_tenure_months = rng.integers(1, 72, n)
    review_comments = rng.poisson(4, n)
    reviewers_requested = rng.integers(1, 5, n)
    prior_failed_builds_30d = rng.poisson(1.1, n)
    open_bugs_linked = rng.poisson(0.8, n)
    dependency_touched = rng.binomial(1, 0.22, n)
    test_files_changed = rng.poisson(2.0, n)
    ai_assisted = rng.binomial(1, 0.34, n)
    day_of_week = rng.integers(0, 7, n)

    complexity = (
        0.028 * files_changed
        + 0.0022 * lines_added
        + 0.0028 * lines_deleted
        + 0.25 * dependency_touched
        + 0.09 * open_bugs_linked
        - 0.004 * author_tenure_months
        - 0.08 * test_files_changed
    )

    ci_failure_prob = sigmoid(
        -2.0
        + 0.21 * files_changed
        + 0.0035 * lines_added
        + 0.45 * dependency_touched
        + 0.32 * prior_failed_builds_30d
        + 0.18 * open_bugs_linked
        - 0.12 * test_files_changed
        - 0.16 * ai_assisted
    )
    ci_failed = rng.binomial(1, np.clip(ci_failure_prob, 0.02, 0.92))

    cycle_time_hours = (
        10
        + 3.2 * files_changed
        + 0.04 * lines_added
        + 1.8 * review_comments
        + 6.5 * ci_failed
        + 2.1 * reviewers_requested
        + 4.5 * dependency_touched
        + 1.6 * open_bugs_linked
        - 0.10 * author_tenure_months
        - 1.8 * ai_assisted
        + rng.normal(0, 9, n)
    )
    cycle_time_hours = np.clip(cycle_time_hours, 2, 180)

    incident_prob = sigmoid(
        -3.4
        + 0.018 * cycle_time_hours
        + 0.55 * ci_failed
        + 0.25 * dependency_touched
        + 0.08 * prior_failed_builds_30d
        - 0.05 * test_files_changed
    )
    incident_linked = rng.binomial(1, np.clip(incident_prob, 0.01, 0.55))

    created = pd.date_range("2026-01-01", periods=n, freq="3h")
    df = pd.DataFrame(
        {
            "event_id": [f"evt_{i:05d}" for i in range(n)],
            "created_at": created,
            "team": team,
            "repo": repo,
            "change_type": change_type,
            "files_changed": files_changed,
            "lines_added": lines_added,
            "lines_deleted": lines_deleted,
            "author_tenure_months": author_tenure_months,
            "review_comments": review_comments,
            "reviewers_requested": reviewers_requested,
            "prior_failed_builds_30d": prior_failed_builds_30d,
            "open_bugs_linked": open_bugs_linked,
            "dependency_touched": dependency_touched,
            "test_files_changed": test_files_changed,
            "ai_assisted": ai_assisted,
            "day_of_week": day_of_week,
            "complexity_score": np.round(complexity, 4),
            "ci_failed": ci_failed,
            "cycle_time_hours": np.round(cycle_time_hours, 2),
            "incident_linked": incident_linked,
        }
    )

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    output = RAW_DIR / "engineering_telemetry.csv"
    df.to_csv(output, index=False)
    print(f"Wrote {len(df):,} rows to {output}")


if __name__ == "__main__":
    main()
