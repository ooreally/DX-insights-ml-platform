# Model Evaluation

## PR Delay Risk Model

- Target: `pr_delay_risk`
- Train rows: 2,000
- Test rows: 500
- Accuracy: 0.804
- Precision: 0.845
- Recall: 0.883
- F1: 0.864
- ROC-AUC: 0.878
- Top drivers: files_changed (+1.62), review_comments (+0.63), complexity_score (+0.52), reviewers_requested (+0.41), test_files_changed (+0.37)
- Top permutation impacts: files_changed (F1 drop +0.084), reviewers_requested (F1 drop +0.014), test_files_changed (F1 drop +0.010), team_payments (F1 drop +0.006), complexity_score (F1 drop +0.006)

## CI Failure Risk Model

- Target: `ci_failed`
- Train rows: 2,000
- Test rows: 500
- Accuracy: 0.638
- Precision: 0.645
- Recall: 0.861
- F1: 0.737
- ROC-AUC: 0.683
- Top drivers: files_changed (+0.49), prior_failed_builds_30d (+0.27), complexity_score (+0.19), open_bugs_linked (+0.12), test_files_changed (-0.09)
- Top permutation impacts: files_changed (F1 drop +0.028), complexity_score (F1 drop +0.011), author_tenure_months (F1 drop +0.010), repo_mobile-app (F1 drop +0.009), test_files_changed (F1 drop +0.008)

## Threshold Sweep

### PR Delay Risk

| Threshold | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: |
| 0.30 | 0.804 | 0.957 | 0.874 |
| 0.35 | 0.808 | 0.946 | 0.872 |
| 0.40 | 0.822 | 0.918 | 0.867 |
| 0.45 | 0.835 | 0.903 | 0.868 |
| 0.50 | 0.845 | 0.883 | 0.864 |
| 0.55 | 0.860 | 0.869 | 0.864 |
| 0.60 | 0.882 | 0.827 | 0.853 |
| 0.65 | 0.894 | 0.793 | 0.840 |
| 0.70 | 0.907 | 0.747 | 0.819 |

### CI Failure Risk

| Threshold | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: |
| 0.30 | 0.598 | 0.986 | 0.744 |
| 0.35 | 0.605 | 0.976 | 0.747 |
| 0.40 | 0.617 | 0.963 | 0.752 |
| 0.45 | 0.631 | 0.929 | 0.752 |
| 0.50 | 0.645 | 0.861 | 0.737 |
| 0.55 | 0.666 | 0.790 | 0.723 |
| 0.60 | 0.692 | 0.709 | 0.700 |
| 0.65 | 0.730 | 0.576 | 0.644 |
| 0.70 | 0.746 | 0.468 | 0.575 |
