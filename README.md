# Corporate Operations Agentic AI Assistant

Day 1 establishes the scope, architecture decisions, governance framework, and repository controls for a 15-day industry-level implementation of a corporate operations assistant with human approval controls.

## Objective

The assistant will help synthetic corporate users answer policy questions, plan operational workflows, analyze approved operational data, and prepare reports or follow-up drafts. It will use approved tools under least-privilege permissions and will request human approval before sensitive or consequential actions.

The system is local-first: Ollama is the default inference path, local files/SQL are the default data path, and an optional free-tier PostgreSQL provider such as Supabase can be configured without making the project dependent on paid services.

## Day 1 deliverables

- Project scope and 15-day schedule: [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) and [docs/PROJECT_SCOPE.md](docs/PROJECT_SCOPE.md)
- Central governance and safety policy: [docs/GOVERNANCE.md](docs/GOVERNANCE.md)
- KPI definitions: [docs/KPI_DEFINITIONS.md](docs/KPI_DEFINITIONS.md)
- Persistent Codex/developer instructions: [AGENTS.md](AGENTS.md)
- Git branches: `main` and `development`

## Planned technology baseline

Python, LangGraph, LangChain, Ollama, Pandas, NumPy, SQL, LightGBM, JAX, MLflow, FastAPI, Streamlit, Git, Docker, and optional PostgreSQL/Supabase connectivity. No OpenAI account or paid OpenAI API is required.

## Current status

No agent, model chain, tool executor, database schema, API endpoint, or Streamlit interface is implemented yet. Day 1 intentionally delivers documentation and repository foundations only.

## Working agreement

Read [AGENTS.md](AGENTS.md) and [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) before making changes. Treat [docs/GOVERNANCE.md](docs/GOVERNANCE.md) as a release-blocking safety contract: implementation work must not weaken it without an explicit documented decision and review.

## Next step

Day 2 should convert the scope into a local development baseline: environment configuration, dependency pinning, synthetic data fixtures, and a minimal test harness, while keeping the agent itself unimplemented until the planned workflow and policy boundaries are tested.
