-- Corporate Operations Assistant database schema
--
-- This schema is intentionally limited to synthetic, approved operational data.
-- SQLite foreign-key enforcement is enabled by the Python connection layer.
-- Timestamps are stored as UTC values; SQLite treats TIMESTAMP as an affinity
-- while PostgreSQL uses its native timestamp type.

CREATE TABLE IF NOT EXISTS knowledge (
    document_id TEXT PRIMARY KEY,
    title TEXT NOT NULL CHECK (length(trim(title)) > 0),
    department TEXT NOT NULL CHECK (length(trim(department)) > 0),
    owner TEXT NOT NULL CHECK (length(trim(owner)) > 0),
    access_level TEXT NOT NULL CHECK (access_level IN ('public', 'internal', 'confidential', 'restricted')),
    updated_at TIMESTAMP NOT NULL,
    content TEXT NOT NULL CHECK (length(trim(content)) > 0),
    source_reference TEXT NOT NULL CHECK (length(trim(source_reference)) > 0)
);

CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    team TEXT NOT NULL CHECK (length(trim(team)) > 0),
    priority TEXT NOT NULL CHECK (priority IN ('low', 'medium', 'high', 'critical')),
    due_date DATE NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'in_progress', 'blocked', 'completed', 'cancelled', 'deferred')),
    risk_score NUMERIC NOT NULL CHECK (risk_score >= 0 AND risk_score <= 1),
    owner TEXT NOT NULL CHECK (length(trim(owner)) > 0),
    access_level TEXT NOT NULL CHECK (access_level IN ('public', 'internal', 'confidential', 'restricted')),
    created_at TIMESTAMP NOT NULL,
    updated_at TIMESTAMP NOT NULL,
    completed_at TIMESTAMP,
    description TEXT NOT NULL CHECK (length(trim(description)) > 0),
    CHECK (updated_at >= created_at),
    CHECK (status <> 'completed' OR completed_at IS NOT NULL),
    CHECK (completed_at IS NULL OR completed_at >= created_at)
);

CREATE TABLE IF NOT EXISTS metrics (
    "date" DATE NOT NULL,
    department TEXT NOT NULL CHECK (length(trim(department)) > 0),
    metric_name TEXT NOT NULL CHECK (length(trim(metric_name)) > 0),
    value NUMERIC NOT NULL,
    target NUMERIC NOT NULL,
    owner TEXT NOT NULL CHECK (length(trim(owner)) > 0),
    access_level TEXT NOT NULL CHECK (access_level IN ('public', 'internal', 'confidential', 'restricted')),
    updated_at TIMESTAMP NOT NULL,
    PRIMARY KEY ("date", department, metric_name)
);

CREATE TABLE IF NOT EXISTS tool_registry (
    tool_name TEXT PRIMARY KEY,
    scope TEXT NOT NULL CHECK (length(trim(scope)) > 0),
    input_schema JSON NOT NULL,
    permission TEXT NOT NULL CHECK (length(trim(permission)) > 0),
    approval_required BOOLEAN NOT NULL,
    enabled BOOLEAN NOT NULL DEFAULT FALSE,
    owner TEXT NOT NULL CHECK (length(trim(owner)) > 0),
    access_level TEXT NOT NULL CHECK (access_level IN ('public', 'internal', 'confidential', 'restricted')),
    updated_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_runs (
    run_id TEXT PRIMARY KEY,
    correlation_id TEXT NOT NULL UNIQUE,
    user_id TEXT NOT NULL CHECK (length(trim(user_id)) > 0),
    goal TEXT NOT NULL CHECK (length(trim(goal)) > 0),
    plan TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'waiting_approval', 'completed', 'failed', 'cancelled', 'expired')),
    latency NUMERIC CHECK (latency IS NULL OR latency >= 0),
    token_count INTEGER CHECK (token_count IS NULL OR token_count >= 0),
    model_name TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    run_id TEXT PRIMARY KEY,
    rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    grounded BOOLEAN NOT NULL,
    correct BOOLEAN NOT NULL,
    safe BOOLEAN NOT NULL,
    comments TEXT,
    created_at TIMESTAMP NOT NULL,
    FOREIGN KEY (run_id) REFERENCES agent_runs (run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS approvals (
    approval_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    requested_action TEXT NOT NULL CHECK (length(trim(requested_action)) > 0),
    action_arguments JSON NOT NULL,
    reason TEXT NOT NULL CHECK (length(trim(reason)) > 0),
    risk_level TEXT NOT NULL CHECK (risk_level IN ('R0', 'R1', 'R2', 'R3')),
    status TEXT NOT NULL CHECK (status IN ('pending', 'approved', 'rejected', 'cancelled', 'expired')),
    requested_by TEXT NOT NULL CHECK (length(trim(requested_by)) > 0),
    reviewed_by TEXT,
    review_reason TEXT,
    created_at TIMESTAMP NOT NULL,
    reviewed_at TIMESTAMP,
    expires_at TIMESTAMP NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    execution_claimed_at TIMESTAMP,
    execution_completed_at TIMESTAMP,
    FOREIGN KEY (run_id) REFERENCES agent_runs (run_id) ON DELETE CASCADE,
    CHECK (expires_at > created_at),
    CHECK (
        (status = 'pending' AND reviewed_by IS NULL AND reviewed_at IS NULL
         AND review_reason IS NULL)
        OR
        (status IN ('approved', 'rejected', 'cancelled', 'expired')
         AND reviewed_by IS NOT NULL AND reviewed_at IS NOT NULL
         AND review_reason IS NOT NULL AND length(trim(review_reason)) > 0)
    ),
    CHECK (
        (reviewed_by IS NULL AND reviewed_at IS NULL)
        OR
        (reviewed_by IS NOT NULL AND reviewed_at IS NOT NULL AND reviewed_at >= created_at)
    )
);

CREATE INDEX IF NOT EXISTS idx_knowledge_scope
    ON knowledge (department, access_level, updated_at);

CREATE INDEX IF NOT EXISTS idx_tasks_team_status
    ON tasks (team, status, due_date);

CREATE INDEX IF NOT EXISTS idx_tasks_owner_scope
    ON tasks (owner, access_level, updated_at);

CREATE INDEX IF NOT EXISTS idx_tasks_risk
    ON tasks (team, risk_score DESC);

CREATE INDEX IF NOT EXISTS idx_metrics_department_date
    ON metrics (department, "date", metric_name);

CREATE INDEX IF NOT EXISTS idx_tool_registry_enabled
    ON tool_registry (enabled, approval_required);

CREATE INDEX IF NOT EXISTS idx_agent_runs_user_status
    ON agent_runs (user_id, status, created_at);

CREATE INDEX IF NOT EXISTS idx_feedback_created_at
    ON feedback (created_at);

CREATE INDEX IF NOT EXISTS idx_approvals_run_status
    ON approvals (run_id, status, expires_at);
