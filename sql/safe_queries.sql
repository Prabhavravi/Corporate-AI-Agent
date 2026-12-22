-- Approved, read-only analytical query templates.
--
-- Each block is selected by name through corporate_ops.data_access. The data
-- access layer rejects unknown names and any template that is not a single
-- SELECT/WITH statement. Callers must provide an already-authorized scope.
-- No user-supplied SQL is accepted.

-- name: department_task_counts
-- dialect: common
-- params: team_scope
SELECT
    team AS department,
    status,
    COUNT(*) AS task_count
FROM tasks
WHERE team = :team_scope
  AND access_level IN (:access_level_1, :access_level_2, :access_level_3, :access_level_4)
GROUP BY team, status
ORDER BY status;

-- name: pending_tasks
-- dialect: common
-- params: team_scope
SELECT
    task_id,
    team,
    priority,
    due_date,
    status,
    risk_score,
    owner,
    access_level,
    updated_at,
    description
FROM tasks
WHERE team = :team_scope
  AND access_level IN (:access_level_1, :access_level_2, :access_level_3, :access_level_4)
  AND status IN ('pending', 'in_progress', 'blocked', 'deferred')
ORDER BY
    CASE priority
        WHEN 'critical' THEN 1
        WHEN 'high' THEN 2
        WHEN 'medium' THEN 3
        ELSE 4
    END,
    due_date,
    task_id;

-- name: overdue_tasks
-- dialect: common
-- params: team_scope, as_of_date
SELECT
    task_id,
    team,
    priority,
    due_date,
    status,
    risk_score,
    owner,
    access_level,
    description
FROM tasks
WHERE team = :team_scope
  AND access_level IN (:access_level_1, :access_level_2, :access_level_3, :access_level_4)
  AND due_date < COALESCE(:as_of_date, CURRENT_DATE)
  AND status NOT IN ('completed', 'cancelled')
ORDER BY due_date, risk_score DESC, task_id;

-- name: task_completion_rates
-- dialect: common
-- params: team_scope
SELECT
    team AS department,
    COUNT(*) AS total_tasks,
    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed_tasks,
    ROUND(
        100.0 * SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END)
        / NULLIF(COUNT(*), 0),
        2
    ) AS completion_rate_percent
FROM tasks
WHERE team = :team_scope
  AND access_level IN (:access_level_1, :access_level_2, :access_level_3, :access_level_4)
GROUP BY team;

-- name: department_kpi_comparisons
-- dialect: common
-- params: department_scope, metric_date
SELECT
    "date",
    department,
    metric_name,
    value,
    target,
    value - target AS variance,
    ROUND(100.0 * value / NULLIF(target, 0), 2) AS target_attainment_percent,
    access_level,
    updated_at
FROM metrics
WHERE department = :department_scope
  AND access_level IN (:access_level_1, :access_level_2, :access_level_3, :access_level_4)
  AND "date" = :metric_date
ORDER BY metric_name;

-- name: average_turnaround_time
-- dialect: sqlite
-- params: team_scope
SELECT
    team AS department,
    ROUND(AVG((julianday(completed_at) - julianday(created_at)) * 24.0), 2)
        AS average_turnaround_hours,
    COUNT(*) AS completed_task_count
FROM tasks
WHERE team = :team_scope
  AND access_level IN (:access_level_1, :access_level_2, :access_level_3, :access_level_4)
  AND status = 'completed'
  AND completed_at IS NOT NULL
GROUP BY team;

-- name: average_turnaround_time
-- dialect: postgres
-- params: team_scope
SELECT
    team AS department,
    ROUND((EXTRACT(EPOCH FROM AVG(completed_at - created_at)) / 3600.0)::numeric, 2)
        AS average_turnaround_hours,
    COUNT(*) AS completed_task_count
FROM tasks
WHERE team = %(team_scope)s
  AND access_level IN (%(access_level_1)s, %(access_level_2)s, %(access_level_3)s, %(access_level_4)s)
  AND status = 'completed'
  AND completed_at IS NOT NULL
GROUP BY team;

-- name: operational_risk_summary
-- dialect: common
-- params: team_scope, as_of_date
SELECT
    team AS department,
    COUNT(*) AS open_task_count,
    ROUND(AVG(risk_score), 4) AS average_risk_score,
    SUM(CASE WHEN risk_score >= 0.75 THEN 1 ELSE 0 END) AS high_risk_task_count,
    SUM(
        CASE
            WHEN due_date < COALESCE(:as_of_date, CURRENT_DATE)
             AND status NOT IN ('completed', 'cancelled')
            THEN 1 ELSE 0
        END
    ) AS overdue_task_count
FROM tasks
WHERE team = :team_scope
  AND access_level IN (:access_level_1, :access_level_2, :access_level_3, :access_level_4)
  AND status NOT IN ('completed', 'cancelled')
GROUP BY team;

-- name: operational_trends
-- dialect: common
-- params: team_scope, start_date, end_date
SELECT
    due_date AS date,
    team AS department,
    COUNT(*) AS task_count,
    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed_task_count,
    SUM(CASE WHEN status NOT IN ('completed', 'cancelled') THEN 1 ELSE 0 END) AS open_task_count
FROM tasks
WHERE team = :team_scope
  AND access_level IN (:access_level_1, :access_level_2, :access_level_3, :access_level_4)
  AND due_date >= COALESCE(:start_date, due_date)
  AND due_date <= COALESCE(:end_date, due_date)
GROUP BY due_date, team
ORDER BY due_date;
