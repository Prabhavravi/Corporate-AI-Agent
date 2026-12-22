"""JAX-backed advisory scoring for operational KPI anomalies.

This experiment intentionally has no fitted model artifact.  It uses a small,
versioned numerical scoring function over target-relative KPI deviations and a
robust historical deviation.  The score is evidence for a human or a report;
it is not an authorization, approval, or automatic operational decision.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

try:  # Keep the rest of the agent importable when the optional runtime is absent.
    import jax
    import jax.numpy as jnp
except ImportError:  # pragma: no cover - exercised only in environments without JAX.
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

from analytics.baseline import HIGHER_IS_BETTER_METRICS, LOWER_IS_BETTER_METRICS


MODEL_VERSION = "operational-kpi-anomaly-jax-v1"
REFERENCE_ANOMALY_SHORTFALL = 0.10
DEFAULT_SCORE_THRESHOLD = 0.17  # Selected from validation by scripts/run_jax_experiment.py.
FEATURE_NAMES = ("target_gap", "directional_shortfall", "robust_z_score")
REQUIRED_COLUMNS = ("date", "department", "metric_name", "value", "target")
VALID_METRICS = HIGHER_IS_BETTER_METRICS | LOWER_IS_BETTER_METRICS
_EPSILON = 1e-8
_SCORE_BIAS = -3.0
_SCORE_WEIGHTS = np.asarray((8.0, 2.0, 0.3), dtype=np.float32)


class JAXDependencyError(RuntimeError):
    """Raised when inference is requested without the JAX runtime installed."""


def _require_jax() -> None:
    if jax is None or jnp is None:
        raise JAXDependencyError("JAX is required for operational KPI anomaly scoring")


def _validate_threshold(threshold: float) -> float:
    value = float(threshold)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("threshold must be a finite number between 0 and 1")
    return value


def _validate_metrics(metrics: pd.DataFrame, *, name: str = "metrics") -> pd.DataFrame:
    missing = sorted(set(REQUIRED_COLUMNS) - set(metrics.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
    if metrics.empty:
        raise ValueError(f"{name} must contain at least one KPI observation")
    result = metrics.copy()
    for column in ("department", "metric_name"):
        if result[column].isna().any() or result[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"{name}.{column} contains missing or blank values")
    invalid_metrics = sorted(set(result["metric_name"].astype(str)) - VALID_METRICS)
    if invalid_metrics:
        raise ValueError(f"{name}.metric_name contains unsupported values: {invalid_metrics}")
    result["value"] = pd.to_numeric(result["value"], errors="coerce")
    result["target"] = pd.to_numeric(result["target"], errors="coerce")
    if not np.isfinite(result[["value", "target"]].to_numpy(dtype=float)).all():
        raise ValueError(f"{name}.value and target must contain finite numeric values")
    if result["target"].abs().le(_EPSILON).any():
        raise ValueError(f"{name}.target must not be zero")
    parsed_dates = pd.to_datetime(result["date"], errors="coerce", utc=True, format="mixed")
    if parsed_dates.isna().any():
        raise ValueError(f"{name}.date contains invalid dates")
    result["_date"] = parsed_dates
    result["metric_name"] = result["metric_name"].astype(str)
    result["department"] = result["department"].astype(str)
    return result


def _directional_shortfall(value: np.ndarray, target: np.ndarray, metric_names: Iterable[str]) -> np.ndarray:
    signs = np.asarray(
        [1.0 if metric in HIGHER_IS_BETTER_METRICS else -1.0 for metric in metric_names],
        dtype=float,
    )
    return np.maximum(signs * (target - value) / np.maximum(np.abs(target), _EPSILON), 0.0)


def prepare_kpi_features(
    metrics: pd.DataFrame,
    *,
    reference_metrics: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Prepare finite numeric features without using an anomaly label.

    ``reference_metrics`` is the authorized historical frame used for robust
    per-metric medians and MAD scales.  Callers should use training history for
    validation/test rows to avoid using future observations.
    """

    prepared = _validate_metrics(metrics)
    reference = _validate_metrics(reference_metrics, name="reference_metrics") if reference_metrics is not None else prepared
    grouped = reference.groupby("metric_name", sort=True)["value"]
    medians = grouped.median()
    mad = grouped.apply(
        lambda values: float(
            np.median(
                np.abs(values.to_numpy(dtype=float) - np.median(values.to_numpy(dtype=float)))
            )
        )
    )
    scales = (1.4826 * mad).clip(lower=_EPSILON)

    value = prepared["value"].to_numpy(dtype=float)
    target = prepared["target"].to_numpy(dtype=float)
    metric_names = prepared["metric_name"].tolist()
    target_gap = np.abs(value - target) / np.maximum(np.abs(target), _EPSILON)
    shortfall = _directional_shortfall(value, target, metric_names)
    robust_z = np.abs(value - prepared["metric_name"].map(medians).to_numpy(dtype=float)) / np.maximum(
        prepared["metric_name"].map(scales).to_numpy(dtype=float), _EPSILON
    )
    features = pd.DataFrame(
        {
            "target_gap": target_gap,
            "directional_shortfall": shortfall,
            "robust_z_score": robust_z,
        },
        index=prepared.index,
    )
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("KPI feature preparation produced non-finite values")
    return features.reset_index(drop=True)


if jax is not None:

    @jax.jit
    def _jax_score_kernel(features: Any) -> Any:
        weights = jnp.asarray(_SCORE_WEIGHTS, dtype=jnp.float32)
        logits = _SCORE_BIAS + jnp.asarray(features, dtype=jnp.float32) @ weights
        return jax.nn.sigmoid(logits)


def score_numeric_features(features: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Run the compact JAX scoring kernel over an ``(n_rows, 3)`` matrix."""

    _require_jax()
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"features must have shape (n, {len(FEATURE_NAMES)})")
    if values.shape[0] == 0 or not np.isfinite(values).all():
        raise ValueError("features must contain at least one finite row")
    scores = np.asarray(_jax_score_kernel(jnp.asarray(values)), dtype=float)
    if scores.shape != (values.shape[0],) or not np.isfinite(scores).all():
        raise ValueError("JAX scorer returned invalid output")
    if not np.logical_and(scores >= 0.0, scores <= 1.0).all():
        raise ValueError("JAX anomaly scores must be between 0 and 1")
    return scores


def score_kpi_anomalies(
    metrics: pd.DataFrame,
    *,
    reference_metrics: pd.DataFrame | None = None,
    threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> pd.DataFrame:
    """Return advisory anomaly scores for validated KPI observations."""

    threshold = _validate_threshold(threshold)
    prepared = _validate_metrics(metrics)
    features = prepare_kpi_features(prepared, reference_metrics=reference_metrics)
    scores = score_numeric_features(features)
    output = prepared[["date", "department", "metric_name", "value", "target"]].copy()
    output["target_gap"] = features["target_gap"].to_numpy()
    output["directional_shortfall"] = features["directional_shortfall"].to_numpy()
    output["robust_z_score"] = features["robust_z_score"].to_numpy()
    output["anomaly_score"] = scores
    output["anomaly_flag"] = scores >= threshold
    output["threshold"] = threshold
    output["model_version"] = MODEL_VERSION
    return output.reset_index(drop=True)


def statistical_baseline_scores(
    metrics: pd.DataFrame,
    *,
    reference_metrics: pd.DataFrame | None = None,
) -> np.ndarray:
    """Return a simple robust-z statistical anomaly baseline in the 0–1 range."""

    features = prepare_kpi_features(metrics, reference_metrics=reference_metrics)
    robust_z = features["robust_z_score"].to_numpy(dtype=float)
    scores = 1.0 - np.exp(-robust_z / 2.0)
    return np.clip(scores, 0.0, 1.0)


def material_shortfall_labels(metrics: pd.DataFrame, *, minimum_shortfall: float = REFERENCE_ANOMALY_SHORTFALL) -> np.ndarray:
    """Define the pre-registered synthetic evaluation label from KPI direction."""

    if not np.isfinite(float(minimum_shortfall)) or minimum_shortfall <= 0:
        raise ValueError("minimum_shortfall must be positive and finite")
    features = prepare_kpi_features(metrics)
    return (features["directional_shortfall"].to_numpy(dtype=float) >= float(minimum_shortfall)).astype(int)


def evaluate_scores(scores: np.ndarray, labels: np.ndarray, *, threshold: float) -> dict[str, float | int]:
    """Evaluate binary anomaly flags at a preselected threshold."""

    threshold = _validate_threshold(threshold)
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if scores.ndim != 1 or labels.ndim != 1 or len(scores) != len(labels) or len(scores) == 0:
        raise ValueError("scores and labels must be non-empty one-dimensional arrays of equal length")
    if not np.isfinite(scores).all() or not np.isin(labels, (0, 1)).all():
        raise ValueError("scores must be finite and labels must be binary")
    predicted = scores >= threshold
    actual = labels == 1
    true_positive = int(np.logical_and(predicted, actual).sum())
    false_positive = int(np.logical_and(predicted, ~actual).sum())
    false_negative = int(np.logical_and(~predicted, actual).sum())
    true_negative = int(np.logical_and(~predicted, ~actual).sum())
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    sensitivity = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    specificity = true_negative / (true_negative + false_positive) if true_negative + false_positive else 0.0
    return {
        "threshold": threshold,
        "accuracy": (true_positive + true_negative) / len(labels),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "balanced_accuracy": (sensitivity + specificity) / 2.0,
        "actual_positive_count": int(actual.sum()),
        "predicted_positive_count": int(predicted.sum()),
    }


def select_threshold(scores: np.ndarray, labels: np.ndarray) -> dict[str, float | int]:
    """Select a threshold using validation F1, with deterministic tie-breaking."""

    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if len(np.unique(labels)) != 2:
        raise ValueError("threshold selection requires both positive and negative validation labels")
    candidates = np.unique(np.round(np.linspace(0.01, 0.99, 99), 2))
    evaluations = [evaluate_scores(scores, labels, threshold=float(candidate)) for candidate in candidates]
    best = max(evaluations, key=lambda item: (float(item["f1"]), float(item["precision"]), -float(item["threshold"])))
    return dict(best)
