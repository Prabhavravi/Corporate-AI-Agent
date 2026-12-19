# Day 5 — Validated Ollama structured outputs

The LLM layer is local-first and advisory. It contains three independent
components:

- `IntentIdentifier` classifies a request into one of the supported intent
  categories, including `unauthorized_request` and `ambiguous_request`.
- `PlanGenerator` proposes a typed plan with steps, tool call shapes,
  dependencies, outputs, risk, and approval requirement. It does not assign
  permissions or execute tools.
- `ResponseGenerator` drafts an answer from caller-supplied, already
  scope-filtered evidence. Citations and claimed actions are accepted only if
  their identifiers were supplied by the caller.

## Configuration

The defaults can be overridden without code changes:

| Variable | Default | Meaning |
| --- | --- | --- |
| `CORP_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama HTTP endpoint |
| `CORP_OLLAMA_MODEL` | `llama3.2:3b` | Local model tag |
| `CORP_OLLAMA_TEMPERATURE` | `0.0` | Deterministic generation default |
| `CORP_OLLAMA_TIMEOUT_SECONDS` | `30` | Per-call timeout |
| `CORP_LLM_RETRY_LIMIT` | `2` | Retries after the initial call, capped at 5 |

The unprefixed `OLLAMA_*` and `LLM_RETRY_LIMIT` names are accepted as fallback
aliases. The `CORP_*` names take precedence.

Install and run Ollama locally, then pull the configured model:

```bash
# Install Ollama using the official installer for your operating system.
ollama serve
ollama pull llama3.2:3b
```

Install Python dependencies from the pinned requirements file and run the
tests:

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python -m unittest discover -s tests -v
```

The test suite uses fake model responses and does not require a running Ollama
server. A real model call is not part of the Day 5 test contract.

## Reliability and safety contract

LangChain's `ChatOllama.with_structured_output(...)` is used by the production
adapter. Every result is validated again with strict Pydantic models. The
runner recovers fenced or embedded JSON, retries only within the configured
bound, handles malformed output/provider errors/timeouts, and returns a safe
fallback when validation still fails. Validation logs contain component names,
attempt numbers, and error types only; they do not include prompts or raw model
output.

Plan tool names are checked against a deterministic allowlist. Approval-gated
draft tools must retain an approval requirement. Unauthorized or ambiguous
intents never invoke plan generation. These checks are not authentication or
RBAC: a later service/workflow layer must re-check identity, purpose, data
scope, policy, and approval state before any tool call.

Responses are grounded against the evidence and performed-action lists passed
by the caller. The model cannot create a new citation or claim a tool action
that was not supplied. On failure, the response contains no citations and
reports insufficient evidence.

The Day 6 LangGraph workflow and fixed tool executor are documented in
[ARCHITECTURE.md](ARCHITECTURE.md). Authentication/service integration,
approval persistence, API, and UI remain pending; the graph accepts
authenticated identity and scope as caller-supplied inputs and fails closed if
they do not authorize the proposed plan.
