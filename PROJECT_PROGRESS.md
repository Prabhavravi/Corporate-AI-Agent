# Project Progress

Collaborative learning and implementation log for the **Corporate Operations Agentic AI Assistant**.

## Current Status

- **Active branch:** `development` (fast-forwarded to `main` at `522b6c4`)
- **Completed baseline:** Days 1–6 (governance, SQL schema & safe queries, synthetic data pipeline, EDA baseline, validated Ollama/LangChain structured outputs, bounded LangGraph agent core)
- **Current focus:** Walkthrough of the Day 6 agent core (`src/agent/`) — starting with LangGraph fundamentals

## Completed Components

- [x] Day 1: Governance, scope, KPI definitions, Git foundation (`docs/`, `AGENTS.md`)
- [x] Day 2: Provider-neutral SQL schema and named read-only query templates (`sql/`, `src/corporate_ops/`)
- [x] Day 3: Synthetic data generation, cleaning, validation (`src/data/`, `data/`)
- [x] Day 4: Descriptive operational analytics baseline & figures (`src/analytics/`, `reports/`)
- [x] Day 5: Ollama/LangChain structured-output layer (`src/llm/`)
- [x] Day 6: Bounded LangGraph planner–executor–verifier agent core (`src/agent/`)

## Pending Tasks

- [ ] Complete guided walkthrough of `src/agent/` (`state.py`, `policies.py`, `graph.py`, `executor.py`, `planner.py`)
- [ ] Run and inspect `tests/test_agent.py` together
- [ ] Next feature (TBD after walkthrough — e.g., Day 7 scoring evaluation, approval persistence, or service-layer integration)

## Technical Concepts Learned

*(Updated as we complete each walkthrough/task.)*

- Queued: LangGraph (`StateGraph`, `TypedDict` state, nodes, edges, conditional routing)
- Queued: LangChain (model adapters, prompts, structured outputs, callbacks)
- Queued: Parameterized read-only SQL and safe query templates

## Architectural Decisions

- All active development happens on `development`; `main` stays releasable.
- Model output is advisory only; deterministic Python code owns authorization, data scoping, and approval gates.
- LangGraph state (`AgentState`) is execution-scoped and in-memory; it is not a persistent memory store.
- Tools are statically registered with Pydantic input validation and fail-closed error handling.
