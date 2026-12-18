"""Synthetic data generation, preparation, validation, and loading helpers."""

# Keep imports lazy so ``python -m data.generate`` does not import its target
# module before runpy executes it.
__all__ = [
    "DATASET_FILES",
    "DEFAULT_SEED",
    "PreparedDataset",
    "ValidationIssue",
    "ValidationReport",
    "filter_authorized_records",
    "generate_all_datasets",
    "generate_evaluation_cases",
    "load_dataset",
    "load_dataset_bundle",
    "prepare_dataset",
    "prepare_dataset_bundle",
]


def __getattr__(name: str):
    if name in {"PreparedDataset", "ValidationIssue", "ValidationReport", "prepare_dataset"}:
        from .cleaning import PreparedDataset, ValidationIssue, ValidationReport, prepare_dataset

        return locals()[name]
    if name in {"DEFAULT_SEED", "generate_all_datasets", "generate_evaluation_cases"}:
        from .generate import DEFAULT_SEED, generate_all_datasets, generate_evaluation_cases

        return locals()[name]
    if name in {"DATASET_FILES", "filter_authorized_records", "load_dataset", "load_dataset_bundle", "prepare_dataset_bundle"}:
        from .loaders import DATASET_FILES, filter_authorized_records, load_dataset, load_dataset_bundle, prepare_dataset_bundle

        return locals()[name]
    raise AttributeError(name)
