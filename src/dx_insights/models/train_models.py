from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
FEATURE_PATH = ROOT / "data" / "processed" / "dx_features.csv"
GOLD_DIR = ROOT / "data" / "gold"
MODEL_DIR = ROOT / "models"
EXPERIMENT_DIR = ROOT / "experiments"
REPORT_DIR = ROOT / "reports"


BASE_FEATURES = [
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
    "complexity_score",
    "total_lines_changed",
    "review_load",
    "test_coverage_proxy",
    "is_weekend",
]


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30, 30)
    return 1 / (1 + np.exp(-x))


def standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std == 0] = 1
    return (train - mean) / std, (test - mean) / std, mean, std


def fit_logistic_regression(x: np.ndarray, y: np.ndarray, learning_rate: float = 0.08, epochs: int = 1800) -> np.ndarray:
    x_bias = np.c_[np.ones(x.shape[0]), x]
    weights = np.zeros(x_bias.shape[1])
    for _ in range(epochs):
        predictions = sigmoid(x_bias @ weights)
        gradient = (x_bias.T @ (predictions - y)) / len(y)
        weights -= learning_rate * gradient
    return weights


def predict_proba(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    x_bias = np.c_[np.ones(x.shape[0]), x]
    return sigmoid(x_bias @ weights)


def metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (proba >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    accuracy = (tp + tn) / max(len(y_true), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def roc_auc(y_true: np.ndarray, proba: np.ndarray) -> float:
    order = np.argsort(proba)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(proba) + 1)
    positives = y_true == 1
    n_pos = int(positives.sum())
    n_neg = int((~positives).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.0
    rank_sum = float(ranks[positives].sum())
    auc = (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return round(float(auc), 4)


def threshold_sweep(y_true: np.ndarray, proba: np.ndarray) -> list[dict[str, float]]:
    rows = []
    for threshold in np.arange(0.30, 0.75, 0.05):
        row = metrics(y_true, proba, threshold=float(threshold))
        row["threshold"] = round(float(threshold), 2)
        rows.append(row)
    return rows


def permutation_importance(
    x_test: np.ndarray,
    y_test: np.ndarray,
    weights: np.ndarray,
    feature_names: list[str],
    baseline_f1: float,
) -> list[dict[str, float]]:
    rng = np.random.default_rng(123)
    rows = []
    for idx, feature in enumerate(feature_names):
        shuffled = x_test.copy()
        shuffled[:, idx] = rng.permutation(shuffled[:, idx])
        shuffled_proba = predict_proba(shuffled, weights)
        shuffled_f1 = metrics(y_test, shuffled_proba)["f1"]
        rows.append(
            {
                "feature": feature,
                "baseline_f1": baseline_f1,
                "shuffled_f1": shuffled_f1,
                "f1_drop": round(float(baseline_f1 - shuffled_f1), 4),
            }
        )
    return sorted(rows, key=lambda row: row["f1_drop"], reverse=True)[:10]


def train_model(df: pd.DataFrame, target: str, exclude: list[str]) -> dict:
    encoded_features = [
        c
        for c in df.columns
        if c.startswith("team_")
        or c.startswith("repo_")
        or (c.startswith("change_") and c != "change_type")
    ]
    feature_names = BASE_FEATURES + encoded_features
    feature_names = [f for f in feature_names if f not in exclude]

    train_df = df.sample(frac=0.8, random_state=7)
    test_df = df.drop(train_df.index)

    x_train = train_df[feature_names].astype(float).to_numpy()
    y_train = train_df[target].astype(int).to_numpy()
    x_test = test_df[feature_names].astype(float).to_numpy()
    y_test = test_df[target].astype(int).to_numpy()

    x_train_scaled, x_test_scaled, mean, std = standardize(x_train, x_test)
    weights = fit_logistic_regression(x_train_scaled, y_train)
    proba = predict_proba(x_test_scaled, weights)
    model_metrics = metrics(y_test, proba)
    model_metrics["roc_auc"] = roc_auc(y_test, proba)

    coefficients = dict(zip(["intercept"] + feature_names, weights.round(6).tolist()))
    importance = sorted(
        [{"feature": name, "coefficient": round(float(value), 6)} for name, value in zip(feature_names, weights[1:])],
        key=lambda row: abs(row["coefficient"]),
        reverse=True,
    )[:10]
    threshold_rows = threshold_sweep(y_test, proba)
    permutation_rows = permutation_importance(
        x_test_scaled,
        y_test,
        weights,
        feature_names,
        baseline_f1=model_metrics["f1"],
    )

    return {
        "target": target,
        "model_type": "standardized_logistic_regression_numpy",
        "threshold": 0.5,
        "features": feature_names,
        "standardization": {
            "mean": dict(zip(feature_names, mean.round(6).tolist())),
            "std": dict(zip(feature_names, std.round(6).tolist())),
        },
        "coefficients": coefficients,
        "top_features": importance,
        "permutation_importance": permutation_rows,
        "threshold_sweep": threshold_rows,
        "metrics": model_metrics,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
    }


def score_dataframe(df: pd.DataFrame, model: dict, output_column: str) -> pd.Series:
    feature_names = model["features"]
    x = df[feature_names].astype(float).to_numpy()
    mean = np.array([model["standardization"]["mean"][name] for name in feature_names])
    std = np.array([model["standardization"]["std"][name] for name in feature_names])
    x_scaled = (x - mean) / std
    weights = np.array([model["coefficients"]["intercept"]] + [model["coefficients"][name] for name in feature_names])
    return pd.Series(predict_proba(x_scaled, weights), name=output_column, index=df.index)


def write_reports(pr_model: dict, ci_model: dict) -> None:
    eval_report = REPORT_DIR / "model_evaluation.md"
    eval_report.write_text(
        "\n".join(
            [
                "# Model Evaluation",
                "",
                "## PR Delay Risk Model",
                "",
                f"- Target: `{pr_model['target']}`",
                f"- Train rows: {pr_model['train_rows']:,}",
                f"- Test rows: {pr_model['test_rows']:,}",
                f"- Accuracy: {pr_model['metrics']['accuracy']:.3f}",
                f"- Precision: {pr_model['metrics']['precision']:.3f}",
                f"- Recall: {pr_model['metrics']['recall']:.3f}",
                f"- F1: {pr_model['metrics']['f1']:.3f}",
                f"- ROC-AUC: {pr_model['metrics']['roc_auc']:.3f}",
                "- Top drivers: "
                + ", ".join(f"{x['feature']} ({x['coefficient']:+.2f})" for x in pr_model["top_features"][:5]),
                "- Top permutation impacts: "
                + ", ".join(f"{x['feature']} (F1 drop {x['f1_drop']:+.3f})" for x in pr_model["permutation_importance"][:5]),
                "",
                "## CI Failure Risk Model",
                "",
                f"- Target: `{ci_model['target']}`",
                f"- Train rows: {ci_model['train_rows']:,}",
                f"- Test rows: {ci_model['test_rows']:,}",
                f"- Accuracy: {ci_model['metrics']['accuracy']:.3f}",
                f"- Precision: {ci_model['metrics']['precision']:.3f}",
                f"- Recall: {ci_model['metrics']['recall']:.3f}",
                f"- F1: {ci_model['metrics']['f1']:.3f}",
                f"- ROC-AUC: {ci_model['metrics']['roc_auc']:.3f}",
                "- Top drivers: "
                + ", ".join(f"{x['feature']} ({x['coefficient']:+.2f})" for x in ci_model["top_features"][:5]),
                "- Top permutation impacts: "
                + ", ".join(f"{x['feature']} (F1 drop {x['f1_drop']:+.3f})" for x in ci_model["permutation_importance"][:5]),
                "",
                "## Threshold Sweep",
                "",
                "### PR Delay Risk",
                "",
                "| Threshold | Precision | Recall | F1 |",
                "| ---: | ---: | ---: | ---: |",
                *[
                    f"| {row['threshold']:.2f} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} |"
                    for row in pr_model["threshold_sweep"]
                ],
                "",
                "### CI Failure Risk",
                "",
                "| Threshold | Precision | Recall | F1 |",
                "| ---: | ---: | ---: | ---: |",
                *[
                    f"| {row['threshold']:.2f} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} |"
                    for row in ci_model["threshold_sweep"]
                ],
                "",
            ]
        ),
        encoding="utf-8",
    )

    model_card = REPORT_DIR / "model_card.md"
    model_card.write_text(
        "\n".join(
            [
                "# Model Card: DX Insights Risk Models",
                "",
                "## Intended Use",
                "",
                "These models prioritize engineering workflow risks for developer-experience analytics. They are decision-support tools for team leads and platform teams, not automated performance-management systems.",
                "",
                "## Data",
                "",
                "The current project uses synthetic GitHub/Jira/CI-style telemetry. Features include change size, review load, prior CI failures, test-change ratio, dependency-touch flags, AI-assistance flags, team, repository, and change type.",
                "",
                "## Models",
                "",
                "- PR delay risk: binary logistic model predicting pull requests likely to exceed 48 hours cycle time.",
                "- CI failure risk: binary logistic model predicting failed CI runs.",
                "",
                "## Explainability",
                "",
                "Model coefficients are exported as directional feature drivers. Positive coefficients increase predicted risk; negative coefficients reduce predicted risk. Permutation importance is also reported by measuring F1 degradation after shuffling each feature on the test set.",
                "",
                "## Governance Notes",
                "",
                "- Use aggregate team/process insights, not individual employee scoring.",
                "- Review feature definitions with engineering stakeholders before production use.",
                "- Monitor precision, recall, drift, and false-positive rates after deployment.",
                "- Revalidate thresholds before using the model for operational alerts.",
                "- Treat synthetic-data performance as a demonstration baseline, not a production performance guarantee.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    governance = REPORT_DIR / "governance_checklist.md"
    governance.write_text(
        "\n".join(
            [
                "# AI/ML Governance Checklist",
                "",
                "- [x] Target variables documented",
                "- [x] Training/test split documented",
                "- [x] Evaluation metrics reported",
                "- [x] Top model drivers exported",
                "- [x] Threshold behavior documented",
                "- [x] Permutation-importance explainability generated",
                "- [x] Data quality checks executed before training",
                "- [x] Intended use and misuse documented",
                "- [x] Human review required before operational action",
                "- [ ] Production drift monitoring implemented",
                "- [ ] Access controls integrated with enterprise identity",
                "- [ ] Model approval workflow integrated with governance platform",
                "",
            ]
        ),
        encoding="utf-8",
    )

    interview_notes = REPORT_DIR / "interview_defense.md"
    interview_notes.write_text(
        "\n".join(
            [
                "# Interview Defense Notes",
                "",
                "## One-minute explanation",
                "",
                "This project simulates a DX Insights platform: it ingests engineering telemetry, validates and standardizes it through bronze/silver/gold layers, creates developer-experience features, trains risk models, and produces evaluation, explainability, and governance artifacts.",
                "",
                "## Why these models",
                "",
                "- PR-delay risk helps teams spot review and merge bottlenecks before they become delivery delays.",
                "- CI-failure risk helps platform teams identify changes likely to need extra validation.",
                "",
                "## What I would improve for production",
                "",
                "- Replace synthetic data with approved GitHub/Jira/CI/CD feeds.",
                "- Add identity-aware access controls and aggregate reporting to avoid individual performance scoring.",
                "- Add drift monitoring, scheduled retraining, and governance approval workflows.",
                "- Compare this baseline logistic model with tree-based models once real data is available.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    df = pd.read_csv(FEATURE_PATH)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    pr_model = train_model(df, target="pr_delay_risk", exclude=["cycle_time_hours", "ci_failed"])
    ci_model = train_model(df, target="ci_failed", exclude=["cycle_time_hours", "pr_delay_risk"])

    (MODEL_DIR / "pr_delay_risk_model.json").write_text(json.dumps(pr_model, indent=2), encoding="utf-8")
    (MODEL_DIR / "ci_failure_risk_model.json").write_text(json.dumps(ci_model, indent=2), encoding="utf-8")

    scored = df[
        [
            "event_id",
            "team",
            "repo",
            "change_type",
            "cycle_time_hours",
            "pr_delay_risk",
            "ci_failed",
            "ai_assisted",
        ]
    ].copy()
    scored["pr_delay_risk_score"] = score_dataframe(df, pr_model, "pr_delay_risk_score").round(4)
    scored["ci_failure_risk_score"] = score_dataframe(df, ci_model, "ci_failure_risk_score").round(4)
    scored["pr_delay_risk_prediction"] = (scored["pr_delay_risk_score"] >= pr_model["threshold"]).astype(int)
    scored["ci_failure_risk_prediction"] = (scored["ci_failure_risk_score"] >= ci_model["threshold"]).astype(int)
    scored_path = GOLD_DIR / "dx_scored_events.csv"
    scored.to_csv(scored_path, index=False)

    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    run_summary = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": str(FEATURE_PATH.relative_to(ROOT)),
        "scored_output": str(scored_path.relative_to(ROOT)),
        "models": {
            "pr_delay_risk": {
                "artifact": "models/pr_delay_risk_model.json",
                "metrics": pr_model["metrics"],
            },
            "ci_failure_risk": {
                "artifact": "models/ci_failure_risk_model.json",
                "metrics": ci_model["metrics"],
            },
        },
    }
    (EXPERIMENT_DIR / f"{run_id}.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    (EXPERIMENT_DIR / "latest.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")

    write_reports(pr_model, ci_model)

    print("PR delay metrics:", pr_model["metrics"])
    print("CI failure metrics:", ci_model["metrics"])
    print(f"Wrote model artifacts to {MODEL_DIR}")
    print(f"Wrote scored events to {scored_path}")
    print(f"Wrote experiment metadata to {EXPERIMENT_DIR / 'latest.json'}")
    print(f"Wrote reports to {REPORT_DIR}")


if __name__ == "__main__":
    main()
