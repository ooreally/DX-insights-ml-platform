# DX Insights ML Platform

Portfolio project for AI-enabled developer-experience analytics. The project simulates engineering telemetry from pull requests, CI jobs, deployments, incidents, and AI-tool usage, builds bronze/silver/gold datasets, trains explainable risk models, and generates model-defense and governance artifacts.

## Why this project exists

The target use case is a centralized DX Insights platform that helps engineering leaders measure developer productivity, AI adoption, and developer experience. This repo demonstrates the core ML and governance pieces behind that platform:

- Engineering telemetry integration
- Bronze/silver/gold dataset preparation
- Data quality checks
- Feature engineering
- ML model training and evaluation
- Threshold analysis and permutation-importance explanations
- Model-defense documentation
- Experiment registry metadata
- Governance checklist
- Generated HTML dashboard
- Optional inference API and Streamlit dashboard shells

## Models

| Model | Target | Business use |
| --- | --- | --- |
| PR delay risk | `cycle_time_hours > 48` | Identify pull requests likely to miss review/merge expectations |
| CI failure risk | `ci_failed = 1` | Identify changes likely to break CI so teams can intervene earlier |

Both models are trained using a small from-scratch logistic regression implementation in NumPy. This keeps the project runnable without network installs while still producing real coefficients, metrics, threshold sweeps, scored events, and model artifacts.

## Architecture

```text
Synthetic source telemetry
  -> data/raw/engineering_telemetry.csv
  -> data/bronze/telemetry_events.csv
  -> data/silver/dx_events_clean.csv
  -> data/gold/dx_model_features.csv
  -> models/*.json
  -> data/gold/dx_scored_events.csv
  -> reports/*.md and reports/dx_dashboard.html
```

## Run

Use the bundled Python or any Python environment with `pandas` and `numpy`.

```bash
make all
```

Or run each step directly:

```bash
python3 src/dx_insights/data_generation/generate_telemetry.py
python3 src/dx_insights/pipelines/build_features.py
python3 src/dx_insights/models/train_models.py
python3 src/dx_insights/reporting/build_dashboard.py
python3 src/dx_insights/validation/verify_project.py
```

Generated artifacts:

- `data/raw/engineering_telemetry.csv`
- `data/bronze/telemetry_events.csv`
- `data/silver/dx_events_clean.csv`
- `data/gold/dx_model_features.csv`
- `data/gold/dx_scored_events.csv`
- `data/processed/dx_features.csv`
- `models/pr_delay_risk_model.json`
- `models/ci_failure_risk_model.json`
- `experiments/latest.json`
- `reports/model_evaluation.md`
- `reports/model_card.md`
- `reports/governance_checklist.md`
- `reports/data_catalog.md`
- `reports/interview_defense.md`
- `reports/dx_dashboard.html`

## Optional App Shells

The API and Streamlit dashboard files are intentionally lightweight wrappers around the generated model artifacts:

- `src/dx_insights/api/app.py` uses FastAPI if installed.
- `src/dx_insights/dashboard/dashboard.py` uses Streamlit if installed.

The core ML pipeline does not require either package.

## Resume Summary

Built a DX Insights ML platform that processes synthetic GitHub/Jira/CI telemetry through bronze/silver/gold datasets, engineers developer-productivity features, trains PR-delay and CI-failure risk models, and publishes evaluation, explainability, dashboard, experiment, and governance artifacts for model defense.
