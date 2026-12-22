"""Inference and feature preparation for the task-priority LightGBM model.

Training lives in ``scripts/train_lightgbm.py``.  This module deliberately
contains no fitting code so the agent can only load a reviewed artifact and
produce an advisory score.  The source ``priority`` column is the training
label and is never used by :func:`build_task_features`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AS_OF = pd.Timestamp("2026-12-18 12:00:00", tz="UTC")
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "task_priority_lightgbm.txt"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "models" / "task_priority_lightgbm_config.json"

MODEL_VERSION = "task-priority-lightgbm-v1"
TARGET_COLUMN = "priority"
PRIORITY_LABELS = ("low", "medium", "high", "critical")
PRIORITY_VALUES = {"low": 0.25, "medium": 0.50, "high": 0.75, "critical": 1.00}
VALID_STATUSES = frozenset({"pending", "in_progress", "blocked", "completed", "cancelled", "deferred"})
OPEN_STATUSES = frozenset({"pending", "in_progress", "blocked", "deferred"})

REQUIRED_FEATURE_INPUTS = (
    "task_id",
    "team",
    "due_date",
    "status",
    "risk_score",
    "created_at",
)

FEATURE_DEFINITIONS: tuple[dict[str, str], ...] = (
    {
        "name": "days_until_due",
        "source": "due_date, as_of",
        "description": "Calendar days from the supplied analysis date to the task due date.",
        "leakage_control": "Computed without priority or target-derived fields.",
    },
    {
        "name": "overdue_indicator",
        "source": "days_until_due",
        "description": "1 when due_date is before the supplied analysis date, otherwise 0.",
        "leakage_control": "Uses only the analysis timestamp and due date.",
    },
    {
        "name": "task_age_days",
        "source": "created_at, as_of",
        "description": "Calendar age of the task at the supplied analysis date.",
        "leakage_control": "Does not use updated_at, completed_at, or priority.",
    },
    {
        "name": "risk_score",
        "source": "risk_score",
        "description": "Existing synthetic operational risk indicator, constrained to 0–1.",
        "leakage_control": "Validated source field; it is not derived from priority.",
    },
    {
        "name": "team_workload",
        "source": "team, status in the scoring frame",
        "description": "Open tasks divided by total tasks for the task's team.",
        "leakage_control": "Aggregates status only; priority is excluded.",
    },
    {
        "name": "team_completion_rate",
        "source": "team, status in the reference frame",
        "description": "Completed tasks divided by total tasks for the task's team.",
        "leakage_control": "Reference statistics use lifecycle status only, never priority.",
    },
    {
        "name": "team_mean_risk_score",
        "source": "team, risk_score in the reference frame",
        "description": "Mean source risk score for the task's team.",
        "leakage_control": "Reference statistics use risk_score only, never priority.",
    },
    {
        "name": "team",
        "source": "team",
        "description": "One-hot department/team indicator.",
        "leakage_control": "Categorical source field; no owner or identifier is used.",
    },
    {
        "name": "status",
        "source": "status",
        "description": "One-hot lifecycle status indicator.",
        "leakage_control": "Validated lifecycle field; no completion timestamp is used.",
    },
)


class ModelArtifactError(RuntimeError):
    """Raised when a model artifact is unavailable or fails validation."""


def _as_of_timestamp(as_of: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(as_of)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _validate_task_frame(tasks: pd.DataFrame, *, name: str = "tasks") -> pd.DataFrame:
    missing = sorted(set(REQUIRED_FEATURE_INPUTS) - set(tasks.columns))
    if missing:
        raise ValueError(f"{name} is missing required features: {missing}")
    if tasks.empty:
        raise ValueError(f"{name} must contain at least one task")

    result = tasks.copy()
    if result["task_id"].isna().any() or result["task_id"].astype(str).str.strip().eq("").any():
        raise ValueError(f"{name}.task_id contains missing or blank values")
    for column in ("team", "status"):
        if result[column].isna().any() or result[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"{name}.{column} contains missing or blank values")
    invalid_statuses = sorted(set(result["status"].dropna().astype(str)) - VALID_STATUSES)
    if invalid_statuses:
        raise ValueError(f"{name}.status contains invalid values: {invalid_statuses}")

    result["risk_score"] = pd.to_numeric(result["risk_score"], errors="coerce")
    if result["risk_score"].isna().any() or not result["risk_score"].between(0.0, 1.0, inclusive="both").all():
        raise ValueError(f"{name}.risk_score must contain numeric values between 0 and 1")
    for column in ("due_date", "created_at"):
        parsed = pd.to_datetime(result[column], errors="coerce", utc=True, format="mixed")
        if parsed.isna().any():
            raise ValueError(f"{name}.{column} contains invalid dates")
        result[f"_{column}"] = parsed
    return result


def build_task_features(
    tasks: pd.DataFrame,
    *,
    as_of: Any = DEFAULT_AS_OF,
    reference_tasks: pd.DataFrame | None = None,
    feature_names: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Build the approved, target-free feature matrix for training or scoring.

    ``reference_tasks`` supplies team-level workload and completion aggregates.
    Training uses only the training split as the reference for validation and
    test rows; inference defaults to the caller-supplied authorized task frame.
    """

    prepared = _validate_task_frame(tasks)
    reference = _validate_task_frame(reference_tasks, name="reference_tasks") if reference_tasks is not None else prepared
    reference_as_of = _as_of_timestamp(as_of).normalize()
    team_stats = reference.groupby("team", dropna=False).agg(
        team_task_count=("task_id", "size"),
        team_open_count=("status", lambda values: values.isin(OPEN_STATUSES).sum()),
        team_completed_count=("status", lambda values: values.eq("completed").sum()),
        team_mean_risk_score=("risk_score", "mean"),
    )
    team_stats["team_workload"] = team_stats["team_open_count"] / team_stats["team_task_count"]
    team_stats["team_completion_rate"] = team_stats["team_completed_count"] / team_stats["team_task_count"]

    base = pd.DataFrame(index=prepared.index)
    base["days_until_due"] = (prepared["_due_date"].dt.normalize() - reference_as_of).dt.days.astype(float)
    base["overdue_indicator"] = base["days_until_due"].lt(0).astype(float)
    base["task_age_days"] = (reference_as_of - prepared["_created_at"].dt.normalize()).dt.days.astype(float)
    base["risk_score"] = prepared["risk_score"].astype(float)
    for column in ("team_workload", "team_completion_rate", "team_mean_risk_score"):
        base[column] = prepared["team"].map(team_stats[column]).astype(float)
    categorical = pd.get_dummies(prepared[["team", "status"]].astype(str), prefix=["team", "status"], dtype=float)
    features = pd.concat([base, categorical], axis=1).astype(float)
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Feature engineering produced non-finite values")
    if feature_names is not None:
        features = features.reindex(columns=list(feature_names), fill_value=0.0)
    return features.reset_index(drop=True)


class LightGBMTaskPriorityScorer:
    """Load a reviewed LightGBM artifact and return advisory task scores."""

    def __init__(
        self,
        *,
        model_path: Path = DEFAULT_MODEL_PATH,
        config_path: Path = DEFAULT_CONFIG_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        self._booster: Any | None = None
        self._config: dict[str, Any] | None = None

    def _load(self) -> tuple[Any, dict[str, Any]]:
        if self._booster is not None and self._config is not None:
            return self._booster, self._config
        if not self.model_path.is_file():
            raise ModelArtifactError(f"LightGBM model artifact is unavailable: {self.model_path}")
        if not self.config_path.is_file():
            raise ModelArtifactError(f"LightGBM model configuration is unavailable: {self.config_path}")
        try:
            import lightgbm as lgb

            config = json.loads(self.config_path.read_text(encoding="utf-8"))
            booster = lgb.Booster(model_file=str(self.model_path))
        except (OSError, ValueError, TypeError, ImportError) as exc:
            raise ModelArtifactError("LightGBM model artifact could not be loaded") from exc
        feature_names = config.get("feature_names")
        class_labels = config.get("class_labels")
        if not isinstance(feature_names, list) or not feature_names or class_labels != list(PRIORITY_LABELS):
            raise ModelArtifactError("LightGBM model configuration has an invalid feature or class contract")
        if booster.num_model_per_iteration() != len(PRIORITY_LABELS):
            raise ModelArtifactError("LightGBM artifact does not match the multiclass priority contract")
        self._booster, self._config = booster, config
        return booster, config

    @property
    def model_version(self) -> str:
        return str(self._load()[1].get("model_version", MODEL_VERSION))

    def feature_importance(self, *, limit: int | None = None) -> list[dict[str, Any]]:
        booster, config = self._load()
        names = list(config["feature_names"])
        gains = booster.feature_importance(importance_type="gain")
        splits = booster.feature_importance(importance_type="split")
        result = [
            {"feature": name, "gain": float(gain), "split": int(split)}
            for name, gain, split in zip(names, gains, splits, strict=True)
        ]
        result.sort(key=lambda item: (-item["gain"], item["feature"]))
        return result if limit is None else result[:limit]

    def score(
        self,
        tasks: pd.DataFrame,
        *,
        as_of: Any = DEFAULT_AS_OF,
        reference_tasks: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        booster, config = self._load()
        feature_names = list(config["feature_names"])
        features = build_task_features(
            tasks,
            as_of=as_of,
            reference_tasks=reference_tasks,
            feature_names=feature_names,
        )
        probabilities = np.asarray(booster.predict(features, num_iteration=booster.best_iteration), dtype=float)
        if probabilities.ndim == 1:
            probabilities = probabilities.reshape(1, -1)
        if probabilities.shape != (len(tasks), len(PRIORITY_LABELS)):
            raise ModelArtifactError("LightGBM artifact returned an unexpected probability shape")
        probabilities = np.clip(probabilities, 0.0, 1.0)
        row_sums = probabilities.sum(axis=1, keepdims=True)
        probabilities = np.divide(probabilities, row_sums, out=np.zeros_like(probabilities), where=row_sums > 0)
        predicted_indices = probabilities.argmax(axis=1)
        output = pd.DataFrame(
            {
                "task_id": tasks["task_id"].astype(str).to_numpy(),
                "predicted_priority": [PRIORITY_LABELS[index] for index in predicted_indices],
                "priority_score": probabilities @ np.array([PRIORITY_VALUES[label] for label in PRIORITY_LABELS]),
                "confidence": probabilities.max(axis=1),
                **{
                    f"probability_{label}": probabilities[:, index]
                    for index, label in enumerate(PRIORITY_LABELS)
                },
            }
        )
        if TARGET_COLUMN in tasks.columns:
            output.insert(1, "existing_priority", tasks[TARGET_COLUMN].astype(str).to_numpy())
        output["model_version"] = self.model_version
        if not output["priority_score"].between(0.0, 1.0, inclusive="both").all():
            raise ModelArtifactError("LightGBM priority score fell outside the documented 0–1 range")
        return output


def score_task_priorities(
    tasks: pd.DataFrame,
    *,
    as_of: Any = DEFAULT_AS_OF,
    reference_tasks: pd.DataFrame | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> pd.DataFrame:
    """Score authorized tasks with the reviewed LightGBM priority artifact."""

    return LightGBMTaskPriorityScorer(model_path=model_path, config_path=config_path).score(
        tasks,
        as_of=as_of,
        reference_tasks=reference_tasks,
    )
