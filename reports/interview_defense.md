# Interview Defense Notes

## One-minute explanation

This project simulates a DX Insights platform: it ingests engineering telemetry, validates and standardizes it through bronze/silver/gold layers, creates developer-experience features, trains risk models, and produces evaluation, explainability, and governance artifacts.

## Why these models

- PR-delay risk helps teams spot review and merge bottlenecks before they become delivery delays.
- CI-failure risk helps platform teams identify changes likely to need extra validation.

## What I would improve for production

- Replace synthetic data with approved GitHub/Jira/CI/CD feeds.
- Add identity-aware access controls and aggregate reporting to avoid individual performance scoring.
- Add drift monitoring, scheduled retraining, and governance approval workflows.
- Compare this baseline logistic model with tree-based models once real data is available.
