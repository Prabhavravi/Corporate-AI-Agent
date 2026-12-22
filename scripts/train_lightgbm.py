"""Train and evaluate the synthetic task-priority LightGBM model.

This is the training entry point.  Inference is intentionally kept in
``src/models/lightgbm_model.py`` and the generated model binary is written to
the ignored ``models/`` directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from models.lightgbm_model import (
    DEFAULT_AS_OF,
    FEATURE_DEFINITIONS,
    MODEL_VERSION,
    PRIORITY_LABELS,
    TARGET_COLUMN,
    build_task_features,
)


DEFAULT_SEED = 20261218
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "data" / "synthetic" / "operational_tasks.csv"
DEFAULT_ARTIFACT = Path(__file__).resolve().parents[1] / "models" / "task_priority_lightgbm.txt"
DEFAULT_MODEL_CONFIG = Path(__file__).resolve().parents[1] / "models" / "task_priority_lightgbm_config.json"
DEFAULT_EVALUATION = Path(__file__).resolve().parents[1] / "reports" / "lightgbm_task_priority_evaluation.json"
DEFAULT_IMPORTANCE = Path(__file__).resolve().parents[1] / "reports" / "lightgbm_task_priority_feature_importance.csv"
DEFAULT_FEATURE_DEFINITIONS = Path(__file__).resolve().parents[1] / "reports" / "lightgbm_task_priority_feature_definitions.json"
DEFAULT_CONFIG_REPORT = Path(__file__).resolve().parents[1] / "reports" / "lightgbm_task_priority_config.json"


def _stratified_split(
    tasks: pd.DataFrame,
    *,
    seed: int,
    validation_fraction: float = 0.20,
    test_fraction: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create reproducible, class-preserving train/validation/test frames."""

    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("validation_fraction and test_fraction must be between 0 and 1")
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    validation_indices: list[int] = []
    test_indices: list[int] = []
    for label in PRIORITY_LABELS:
        indices = tasks.index[tasks[TARGET_COLUMN].eq(label)].to_numpy()
        if len(indices) < 3:
            raise ValueError(f"At least three rows are required for class '{label}'")
        indices = rng.permutation(indices)
        test_count = max(1, int(round(len(indices) * test_fraction)))
        validation_count = max(1, int(round(len(indices) * validation_fraction)))
        train_count = len(indices) - test_count - validation_count
        if train_count < 1:
            raise ValueError(f"The split leaves no training rows for class '{label}'")
        train_indices.extend(indices[:train_count].tolist())
        validation_indices.extend(indices[train_count : train_count + validation_count].tolist())
        test_indices.extend(indices[train_count + validation_count :].tolist())
    return (
        tasks.loc[sorted(train_indices)].reset_index(drop=True),
        tasks.loc[sorted(validation_indices)].reset_index(drop=True),
        tasks.loc[sorted(test_indices)].reset_index(drop=True),
    )


def _label_values(frame: pd.DataFrame) -> np.ndarray:
    unknown = sorted(set(frame[TARGET_COLUMN].dropna().astype(str)) - set(PRIORITY_LABELS))
    if unknown or frame[TARGET_COLUMN].isna().any():
        raise ValueError(f"Invalid target labels: {unknown}")
    return frame[TARGET_COLUMN].map({label: index for index, label in enumerate(PRIORITY_LABELS)}).to_numpy(dtype=int)


def _macro_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float | None]:
    predictions = probabilities.argmax(axis=1)
    accuracy = float(np.mean(predictions == y_true))
    precision_values: list[float] = []
    recall_values: list[float] = []
    f1_values: list[float] = []
    auc_values: list[float] = []
    for class_index in range(len(PRIORITY_LABELS)):
        actual = y_true == class_index
        predicted = predictions == class_index
        true_positive = float(np.logical_and(actual, predicted).sum())
        false_positive = float(np.logical_and(~actual, predicted).sum())
        false_negative = float(np.logical_and(actual, ~predicted).sum())
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)

        negative = ~actual
        if actual.any() and negative.any():
            ranks = pd.Series(probabilities[:, class_index]).rank(method="average").to_numpy()
            positive_rank_sum = float(ranks[actual].sum())
            positive_count = int(actual.sum())
            negative_count = int(negative.sum())
            auc_values.append(
                (positive_rank_sum - positive_count * (positive_count + 1) / 2)
                / (positive_count * negative_count)
            )
    return {
        "accuracy": accuracy,
        "precision_macro": float(np.mean(precision_values)),
        "recall_macro": float(np.mean(recall_values)),
        "f1_macro": float(np.mean(f1_values)),
        "roc_auc_ovr_macro": float(np.mean(auc_values)) if auc_values else None,
    }


def _majority_probabilities(y_train: np.ndarray, row_count: int) -> np.ndarray:
    counts = np.bincount(y_train, minlength=len(PRIORITY_LABELS))
    majority = int(counts.argmax())
    result = np.zeros((row_count, len(PRIORITY_LABELS)), dtype=float)
    result[:, majority] = 1.0
    return result


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _display_path(path: Path) -> str:
    """Keep committed configuration portable across checkout locations."""

    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def train_pipeline(
    tasks: pd.DataFrame,
    *,
    as_of: Any = DEFAULT_AS_OF,
    seed: int = DEFAULT_SEED,
    artifact_path: Path = DEFAULT_ARTIFACT,
    model_config_path: Path = DEFAULT_MODEL_CONFIG,
    evaluation_path: Path = DEFAULT_EVALUATION,
    importance_path: Path = DEFAULT_IMPORTANCE,
    feature_definitions_path: Path = DEFAULT_FEATURE_DEFINITIONS,
    config_report_path: Path = DEFAULT_CONFIG_REPORT,
) -> dict[str, Any]:
    """Train, evaluate, and save one reproducible LightGBM model run."""

    required = {"task_id", "priority", "team", "due_date", "status", "risk_score", "created_at"}
    missing = sorted(required - set(tasks.columns))
    if missing:
        raise ValueError(f"tasks is missing required training columns: {missing}")
    frame = tasks.copy().reset_index(drop=True)
    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype(str)
    _label_values(frame)
    train, validation, test = _stratified_split(frame, seed=seed)

    x_train = build_task_features(train, as_of=as_of, reference_tasks=train)
    feature_names = x_train.columns.tolist()
    x_validation = build_task_features(
        validation, as_of=as_of, reference_tasks=train, feature_names=feature_names
    )
    x_test = build_task_features(test, as_of=as_of, reference_tasks=train, feature_names=feature_names)
    y_train, y_validation, y_test = (_label_values(part) for part in (train, validation, test))

    classifier = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(PRIORITY_LABELS),
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=7,
        max_depth=4,
        min_child_samples=5,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        reg_alpha=0.1,
        reg_lambda=0.5,
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    classifier.fit(
        x_train,
        y_train,
        eval_set=[(x_validation, y_validation)],
        eval_metric="multi_logloss",
        callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(0)],
    )
    booster = classifier.booster_
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(artifact_path))

    probabilities = {
        "train": classifier.predict_proba(x_train),
        "validation": classifier.predict_proba(x_validation),
        "test": classifier.predict_proba(x_test),
    }
    y_values = {"train": y_train, "validation": y_validation, "test": y_test}
    model_metrics = {split: _macro_metrics(y_values[split], probabilities[split]) for split in probabilities}
    baseline_test_probabilities = _majority_probabilities(y_train, len(y_test))
    baseline_metrics = _macro_metrics(y_test, baseline_test_probabilities)
    importances = pd.DataFrame(
        {
            "feature": feature_names,
            "gain": booster.feature_importance(importance_type="gain"),
            "split": booster.feature_importance(importance_type="split"),
        }
    ).sort_values(["gain", "feature"], ascending=[False, True], kind="stable")
    importance_path.parent.mkdir(parents=True, exist_ok=True)
    importances.to_csv(importance_path, index=False)

    parsed_as_of = pd.Timestamp(as_of)
    if parsed_as_of.tzinfo is None:
        parsed_as_of = parsed_as_of.tz_localize("UTC")
    else:
        parsed_as_of = parsed_as_of.tz_convert("UTC")
    config = {
        "model_version": MODEL_VERSION,
        "backend": "lightgbm",
        "target": TARGET_COLUMN,
        "class_labels": list(PRIORITY_LABELS),
        "feature_names": feature_names,
        "feature_definitions": list(FEATURE_DEFINITIONS),
        "as_of": parsed_as_of.isoformat(),
        "seed": seed,
        "split": {"train_fraction": 0.60, "validation_fraction": 0.20, "test_fraction": 0.20},
        "rows": {"all": len(frame), "train": len(train), "validation": len(validation), "test": len(test)},
        "class_counts": {label: int(frame[TARGET_COLUMN].eq(label).sum()) for label in PRIORITY_LABELS},
        "hyperparameters": classifier.get_params(),
        "artifact_path": _display_path(artifact_path),
    }
    _write_json(model_config_path, config)
    _write_json(feature_definitions_path, {"target": TARGET_COLUMN, "feature_definitions": list(FEATURE_DEFINITIONS), "feature_names": feature_names})
    _write_json(config_report_path, config)
    evaluation = {
        "model_version": MODEL_VERSION,
        "target": TARGET_COLUMN,
        "target_definition": "Existing synthetic task priority label: low, medium, high, or critical.",
        "label_leakage_control": "priority is the label and is excluded from every feature matrix.",
        "seed": seed,
        "as_of": parsed_as_of.isoformat(),
        "split_rows": config["rows"],
        "model": model_metrics,
        "majority_baseline_test": baseline_metrics,
        "test_improvement_over_baseline": {
            metric: (
                model_metrics["test"][metric] - baseline_metrics[metric]
                if model_metrics["test"][metric] is not None and baseline_metrics[metric] is not None
                else None
            )
            for metric in baseline_metrics
        },
        "limitations": [
            "The dataset contains 120 synthetic snapshot rows and should not be treated as production validation.",
            "Status and team aggregates reflect the supplied operational frame; they are not causal drivers.",
            "The score is advisory and does not authorize, prioritize automatically, or execute any action.",
        ],
    }
    _write_json(evaluation_path, evaluation)
    return {"config": config, "evaluation": evaluation, "importance": importances}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--as-of", default=DEFAULT_AS_OF.isoformat())
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    args = parser.parse_args()
    tasks = pd.read_csv(args.input)
    result = train_pipeline(tasks, as_of=args.as_of, seed=args.seed, artifact_path=args.artifact)
    print(json.dumps({"artifact": result["config"]["artifact_path"], "test_metrics": result["evaluation"]["model"]["test"]}, indent=2))


if __name__ == "__main__":
    main()
