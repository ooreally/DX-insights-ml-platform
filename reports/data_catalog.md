# Data Catalog

| Layer | Dataset | Purpose |
| --- | --- | --- |
| Raw | `data/raw/engineering_telemetry.csv` | Synthetic source extract from GitHub/Jira/CI-style systems |
| Bronze | `data/bronze/telemetry_events.csv` | Ingested source events with ingestion timestamp |
| Silver | `data/silver/dx_events_clean.csv` | Validated and standardized engineering telemetry |
| Gold | `data/gold/dx_model_features.csv` | ML-ready feature table for PR-delay and CI-failure models |

## Gold Feature Highlights

- `total_lines_changed`: combined code churn proxy
- `review_load`: review discussion and reviewer coordination proxy
- `test_coverage_proxy`: test files changed relative to total files changed
- `pr_delay_risk`: target flag for PR cycle time above 48 hours
- `ci_failed`: target flag for CI failure risk
