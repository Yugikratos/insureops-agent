CREATE OR REPLACE FUNCTION {{tools}}.get_dq_failures(
  run_id STRING COMMENT 'A run ID, or latest for the newest real run'
)
RETURNS TABLE (
  run_id STRING, rule STRING, level STRING, checked_table STRING, failed_rows BIGINT,
  new_rows BIGINT, old_rows BIGINT, new_batch_dates BIGINT, first_new_batch DATE,
  last_new_batch DATE, compared_with STRING, code_released_since_last_run BOOLEAN
)
COMMENT 'Lists the data-quality rules that failed in a run. The checks cover every claim each time, so new_rows counts failures the previous run did not have, and old_rows those it already had.'
RETURN
  WITH chosen AS (
    SELECT * FROM {{ops}}.dq_runs r
    WHERE r.run_id = CASE WHEN get_dq_failures.run_id = 'latest'
      THEN (SELECT max_by(x.run_id, x.run_time) FROM {{ops}}.dq_runs x WHERE NOT x.simulated)
      ELSE get_dq_failures.run_id END
  )
  SELECT
    c.run_id, f.rule, f.level, concat('{{prefix}}', f.checked_table), count(*),
    count_if(f.is_new), count_if(NOT f.is_new),
    count(DISTINCT CASE WHEN f.is_new THEN f.batch_date END),
    min(CASE WHEN f.is_new THEN f.batch_date END), max(CASE WHEN f.is_new THEN f.batch_date END),
    coalesce(c.previous_run_id, 'no earlier run'),
    c.previous_code_version IS NOT NULL AND c.previous_code_version <> c.code_version
  FROM chosen c JOIN {{ops}}.dq_failures f ON f.run_id = c.run_id
  GROUP BY ALL
  ORDER BY count_if(f.is_new) DESC, f.rule, concat('{{prefix}}', f.checked_table);
