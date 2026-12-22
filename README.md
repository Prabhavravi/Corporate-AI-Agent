# Corporate Operations Agentic AI Assistant

Day 1 established the scope and governance foundation. Day 2 adds the local-first
SQL data model, Day 3 adds synthetic data preparation, Day 4 adds deterministic
analytics, and Day 5 adds validated local Ollama structured-output components.

## Objective

The assistant will help synthetic corporate users answer policy questions, plan operational workflows, analyze approved operational data, and prepare reports or follow-up drafts. It will use approved tools under least-privilege permissions and will request human approval before sensitive or consequential actions.

The system is local-first: Ollama is the default inference path, local files/SQL are the default data path, and an optional free-tier PostgreSQL provider such as Supabase can be configured without making the project dependent on paid services.

## Deliverables

- Project scope and 15-day schedule: [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) and [docs/PROJECT_SCOPE.md](docs/PROJECT_SCOPE.md)
- Central governance and safety policy: [docs/GOVERNANCE.md](docs/GOVERNANCE.md)
- KPI definitions: [docs/KPI_DEFINITIONS.md](docs/KPI_DEFINITIONS.md)
- Persistent Codex/developer instructions: [AGENTS.md](AGENTS.md)
- SQL schema: [sql/schema.sql](sql/schema.sql)
- Read-only analytical queries: [sql/safe_queries.sql](sql/safe_queries.sql)
- Data dictionary: [docs/data_dictionary.md](docs/data_dictionary.md)
- Progress log: [docs/IMPLEMENTATION_PROGRESS.md](docs/IMPLEMENTATION_PROGRESS.md)
- Analytics baseline: [docs/analytics_baseline.md](docs/analytics_baseline.md),
  [notebooks/eda_baseline.ipynb](notebooks/eda_baseline.ipynb), and generated
  figures in [reports/figures](reports/figures)
- LightGBM task-priority model: [docs/lightgbm_task_priority.md](docs/lightgbm_task_priority.md),
  training entry point [scripts/train_lightgbm.py](scripts/train_lightgbm.py),
  and evaluation outputs in [reports](reports)
- JAX operational KPI anomaly experiment: [docs/jax_kpi_anomaly.md](docs/jax_kpi_anomaly.md),
  reproducible runner [scripts/run_jax_experiment.py](scripts/run_jax_experiment.py),
  and [evaluation report](reports/jax_kpi_anomaly_evaluation.json)
- LLM structured-output contract: [docs/LLM_COMPONENTS.md](docs/LLM_COMPONENTS.md)
- LangGraph agent architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Git branches: `main` and `development`

## Planned technology baseline

Python, LangGraph, LangChain, Ollama, Pandas, NumPy, SQL, LightGBM, JAX, MLflow, FastAPI, Streamlit, Git, Docker, and optional PostgreSQL/Supabase connectivity. No OpenAI account or paid OpenAI API is required.

## Current status

The Day 9 LangGraph workflow, fixed tool registry, bounded executor, and
planner-executor-verifier tests are implemented. The Day 5 model layer provides
three independently tested, validated components over Ollama. The graph
performs deterministic role, allowlist, approval, data-scope, timeout,
cancellation, recovery, and citation controls; it does not mutate records or
send messages. API and Streamlit interfaces remain pending. The Day 4
descriptive analytics baseline is available through Pandas/NumPy with
Matplotlib/Seaborn figures. The LightGBM task-priority pipeline is available
with a reproducible split, baseline comparison, feature importance, and
advisory tool integration; its current synthetic test score is below the
majority baseline. The JAX operational KPI anomaly scorer is also available
through the fixed advisory tool, with validation-selected thresholds and a
reproducible baseline comparison. The Day 2 database foundation is available through SQLite by default;
PostgreSQL/Supabase remains optional and environment-configured.

Initialize a local database without committing the generated file:

```bash
python scripts/init_db.py
```

The safe query repository accepts only named templates from
`sql/safe_queries.sql`; it does not expose unrestricted SQL execution. Install
`requirements-postgres.txt` only when using the optional PostgreSQL adapter.

## Working agreement

Read [AGENTS.md](AGENTS.md) and [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) before making changes. Treat [docs/GOVERNANCE.md](docs/GOVERNANCE.md) as a release-blocking safety contract: implementation work must not weaken it without an explicit documented decision and review.

## Local model setup

See [docs/LLM_COMPONENTS.md](docs/LLM_COMPONENTS.md) for Ollama installation,
model pull, environment configuration, structured-output safety behavior, and
test commands.

## Next step

The next implementation slice should connect the graph to an authenticated
service-layer identity/RBAC boundary and approval persistence, while keeping
executable external actions out of scope.
