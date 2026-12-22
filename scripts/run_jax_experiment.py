"""Run the reproducible JAX operational KPI anomaly experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from models.jax_model import (
    DEFAULT_SCORE_THRESHOLD,
    FEATURE_NAMES,
    MODEL_VERSION,
    REFERENCE_ANOMALY_SHORTFALL,
    _SCORE_BIAS,
    _SCORE_WEIGHTS,
    evaluate_scores,
    material_shortfall_labels,
    score_kpi_anomalies,
    select_threshold,
    statistical_baseline_scores,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "synthetic" / "department_metrics.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "jax_kpi_anomaly_evaluation.json"
SEED = 20261218


def _split_by_date(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    dates = sorted(pd.to_datetime(metrics["date"], errors="raise", format="mixed").dt.strftime("%Y-%m-%d").unique())
    if len(dates) < 4:
        raise ValueError("at least four dates are required for train/validation/test evaluation")
    train_dates, validation_dates, test_dates = dates[:-2], dates[-2:-1], dates[-1:]
    normalized = metrics.assign(_date=metrics["date"].astype(str).str[:10])
    return (
        normalized[normalized["_date"].isin(train_dates)].drop(columns="_date").reset_index(drop=True),
        normalized[normalized["_date"].isin(validation_dates)].drop(columns="_date").reset_index(drop=True),
        normalized[normalized["_date"].isin(test_dates)].drop(columns="_date").reset_index(drop=True),
        {"train": train_dates, "validation": validation_dates, "test": test_dates},
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_experiment(metrics: pd.DataFrame) -> dict[str, Any]:
    """Score chronological splits and select both thresholds on validation only."""

    train, validation, test, split_dates = _split_by_date(metrics)
    validation_scores = score_kpi_anomalies(validation, reference_metrics=train, threshold=0.5)["anomaly_score"].to_numpy()
    test_scores = score_kpi_anomalies(test, reference_metrics=train, threshold=0.5)["anomaly_score"].to_numpy()
    validation_baseline = statistical_baseline_scores(validation, reference_metrics=train)
    test_baseline = statistical_baseline_scores(test, reference_metrics=train)
    validation_labels = material_shortfall_labels(validation)
    test_labels = material_shortfall_labels(test)

    jax_threshold = select_threshold(validation_scores, validation_labels)
    baseline_threshold = select_threshold(validation_baseline, validation_labels)
    return {
        "experiment": "operational_kpi_anomaly_scoring",
        "model_version": MODEL_VERSION,
        "backend": "jax",
        "seed": SEED,
        "task": "Flag KPI observations with a direction-aware target shortfall and robust historical deviation.",
        "features": list(FEATURE_NAMES),
        "score_function": {
            "type": "fixed_sigmoid_linear_score",
            "bias": _SCORE_BIAS,
            "weights": {name: float(weight) for name, weight in zip(FEATURE_NAMES, _SCORE_WEIGHTS, strict=True)},
            "jax_array_dtype": "float32",
            "training_required": False,
        },
        "label_definition": {
            "name": "material_directional_shortfall",
            "minimum_shortfall": REFERENCE_ANOMALY_SHORTFALL,
            "description": "Synthetic evaluation reference label: a KPI misses its direction-aware target by at least 10%.",
        },
        "split": {"dates": split_dates, "rows": {"train": len(train), "validation": len(validation), "test": len(test)}},
        "threshold_selection": {
            "selection_split": "validation",
            "objective": "F1, then precision, then lower threshold as deterministic tie-breakers",
            "jax": jax_threshold,
            "statistical_baseline": baseline_threshold,
        },
        "evaluation": {
            "jax_validation": evaluate_scores(validation_scores, validation_labels, threshold=float(jax_threshold["threshold"])),
            "jax_test": evaluate_scores(test_scores, test_labels, threshold=float(jax_threshold["threshold"])),
            "statistical_baseline_validation": evaluate_scores(
                validation_baseline, validation_labels, threshold=float(baseline_threshold["threshold"])
            ),
            "statistical_baseline_test": evaluate_scores(
                test_baseline, test_labels, threshold=float(baseline_threshold["threshold"])
            ),
        },
        "limitations": [
            "The 120-row, synthetic KPI snapshot is too small for production validation.",
            "The fixed score is a transparent experiment, not a trained predictive model.",
            "The evaluation label is a target-deviation reference rule and is not an independently adjudicated incident label.",
            "Scores support review and reporting only; they do not authorize, prioritize, or execute work.",
        ],
        "inference_default_threshold": DEFAULT_SCORE_THRESHOLD,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run_experiment(pd.read_csv(args.input))
    _write_json(args.output, result)
    print(json.dumps(result["evaluation"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
