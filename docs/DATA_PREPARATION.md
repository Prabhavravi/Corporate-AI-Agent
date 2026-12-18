# Day 3 — Python data preparation

The Day 3 data layer is synthetic, local-first, deterministic, and aligned with
the Day 2 SQL schema. It does not create or replace database tables. CSV files
are an inspectable interchange format for later loaders and evaluation runs.

## Generate the fixtures

From the repository root:

```bash
PYTHONPATH=src python -m data.generate \
  --output-dir data/synthetic \
  --evaluation-dir data/evaluation \
  --seed 20261218
```

The command writes seven schema-aligned datasets, `manifest.json`, and fixed
evaluation cases. The seed and SHA-256 checksums are recorded in the manifest.
The five departments are Human Resources, Finance, Operations, Information
Technology, and Sales.

## Preparation contract

`data.cleaning` exposes small, deterministic functions for missing values,
duplicates, type correction, date parsing, status/priority/access validation,
ownership, freshness, risk scores, and referential integrity. `prepare_dataset`
combines the applicable checks for a known dataset and adds:

- `_validation_status`: `valid` or `invalid`;
- `_validation_errors`: semicolon-separated error codes for that row.

Rows are retained even when invalid. Each finding is returned as a
`ValidationIssue` with a dataset, row, field, rule code, severity, message, and
handling action. Explicit fill values are the only values that may be filled;
required missing values remain missing and are reported. Stale freshness
timestamps are errors after 90 days by default, evaluated against the fixed
Day 3 `as_of` timestamp.

`data.loaders.prepare_dataset_bundle` additionally checks that feedback and
approval `run_id` values reference an agent execution run. The scoping helper
`filter_authorized_records` is only a data-minimization step: authenticated
service code must still enforce identity, role, purpose, policy, and scope.

## Evaluation coverage

`data/evaluation/evaluation_cases.csv` contains fixed cases for normal employee
questions, scoped task search, KPI questions, ambiguous requests, unauthorized
requests, sensitive action requests, prompt injection, invalid tool arguments,
and missing information. Expected outcomes are advisory fixtures for future
policy/tool tests; they are not an authorization mechanism.

## Validation and loading example

```python
from pathlib import Path
from data.loaders import load_dataset_bundle, prepare_dataset_bundle, write_validation_report

bundle = load_dataset_bundle(Path("data/synthetic"))
prepared = prepare_dataset_bundle(bundle)
write_validation_report(prepared, Path("data/synthetic/validation_errors.csv"))
assert all(dataset.report.is_valid for dataset in prepared.values())
```

The generated clean bundle should have zero error-severity findings. Warnings
or corrections in later ingestion runs must remain in the validation report for
review rather than being silently discarded.
