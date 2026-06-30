# Model Card: DX Insights Risk Models

## Intended Use

These models prioritize engineering workflow risks for developer-experience analytics. They are decision-support tools for team leads and platform teams, not automated performance-management systems.

## Data

The current project uses synthetic GitHub/Jira/CI-style telemetry. Features include change size, review load, prior CI failures, test-change ratio, dependency-touch flags, AI-assistance flags, team, repository, and change type.

## Models

- PR delay risk: binary logistic model predicting pull requests likely to exceed 48 hours cycle time.
- CI failure risk: binary logistic model predicting failed CI runs.

## Explainability

Model coefficients are exported as directional feature drivers. Positive coefficients increase predicted risk; negative coefficients reduce predicted risk. Permutation importance is also reported by measuring F1 degradation after shuffling each feature on the test set.

## Governance Notes

- Use aggregate team/process insights, not individual employee scoring.
- Review feature definitions with engineering stakeholders before production use.
- Monitor precision, recall, drift, and false-positive rates after deployment.
- Revalidate thresholds before using the model for operational alerts.
- Treat synthetic-data performance as a demonstration baseline, not a production performance guarantee.
