CREATE OR REPLACE FUNCTION {{tools}}.compare_with_raw(
  run_id STRING COMMENT 'A run ID, or latest for the newest real run',
  rule STRING COMMENT 'Name of the failed rule, such as policy_exists'
)
RETURNS TABLE (
  source_file STRING, batch_date DATE, rows_in_file BIGINT, new_rows BIGINT, wrong_in_raw BIGINT,
  right_in_raw BIGINT, not_in_raw BIGINT, copies_in_same_file BIGINT,
  copies_from_another_file BIGINT, copies_from_another_load BIGINT, policy_not_sent BIGINT,
  strange_policy_ids BIGINT, times_loaded BIGINT, load_run_ids STRING, same_rows_in STRING, rows_in_both BIGINT,
  column_checked STRING, raw_format STRING, usual_format STRING, changed_rows BIGINT,
  rows_like_this BIGINT, format_changed_on DATE, readable_as STRING
)
COMMENT 'Compares the new failing rows of a rule with the raw layer: one line for all files, then one for each of the 20 files with most of them. wrong_in_raw rows were already wrong when they arrived, right_in_raw rows only went wrong on our side. For duplicates it counts where the copies come from: copies_from_another_load means that several of our runs (load_run_ids) loaded this one file, and copies_from_another_file that the source sent the same rows in another file (same_rows_in). policy_not_sent rows have a policy that is in none of the files, and strange_policy_ids rows have an ID unlike every ID in them. changed_rows are written or filled differently since format_changed_on, and rows_like_this of the rows have the column and format shown. In a format, N stands for digits and A or a for letters.'
RETURN
  WITH failed AS (
    SELECT f.* FROM {{ops}}.dq_failures f
    WHERE f.level = 'row' AND f.is_new AND f.rule = compare_with_raw.rule
      AND f.run_id = CASE WHEN compare_with_raw.run_id = 'latest'
        THEN (SELECT max_by(x.run_id, x.run_time) FROM {{ops}}.dq_runs x WHERE NOT x.simulated)
        ELSE compare_with_raw.run_id END
  ),
  per_file AS (
    SELECT
      run_id, source_file, batch_date, count(*) AS new_rows,
      count_if(wrong_in_raw) AS wrong_in_raw, count_if(NOT wrong_in_raw) AS right_in_raw,
      count_if(raw_row IS NULL) AS not_in_raw,
      count_if(copy_of = 'a row in the same file') AS copies_in_same_file,
      count_if(copy_of = 'a row in another file') AS copies_from_another_file,
      count_if(copy_of = 'the same file, loaded by another run') AS copies_from_another_load,
      count_if(NOT policy_sent AND NOT coalesce(strange_policy_id, false)) AS policy_not_sent,
      count_if(strange_policy_id) AS strange_policy_ids,
      count_if(format_changed_on IS NOT NULL) AS changed_rows,
      -- What most of the changed rows have in common, or most of all rows if none changed.
      row_number() OVER (ORDER BY count(*) DESC, source_file) AS place
    FROM failed GROUP BY run_id, source_file, batch_date
  ),
  written AS (
    SELECT * FROM (
      SELECT
        source_file, column_checked, raw_format, usual_format, format_changed_on, readable_as,
        count(*) AS rows_like_this,
        row_number() OVER (
          PARTITION BY source_file
          ORDER BY format_changed_on IS NULL, count(*) DESC, column_checked, raw_format
        ) AS place
      FROM failed
      GROUP BY
        source_file, column_checked, raw_format, usual_format, format_changed_on, readable_as
    ) WHERE place = 1
  ),
  lines AS (
    SELECT
      0 AS place, 'all files' AS source_file, CAST(NULL AS DATE) AS batch_date,
      CAST(NULL AS BIGINT) AS rows_in_file, sum(new_rows) AS new_rows,
      sum(wrong_in_raw) AS wrong_in_raw, sum(right_in_raw) AS right_in_raw,
      sum(not_in_raw) AS not_in_raw, sum(copies_in_same_file) AS copies_in_same_file,
      sum(copies_from_another_file) AS copies_from_another_file,
      sum(copies_from_another_load) AS copies_from_another_load,
      sum(policy_not_sent) AS policy_not_sent, sum(strange_policy_ids) AS strange_policy_ids,
      CAST(NULL AS BIGINT) AS times_loaded,
      CAST(NULL AS STRING) AS load_run_ids, CAST(NULL AS STRING) AS same_rows_in,
      CAST(NULL AS BIGINT) AS rows_in_both, CAST(NULL AS STRING) AS column_checked,
      CAST(NULL AS STRING) AS raw_format, CAST(NULL AS STRING) AS usual_format,
      sum(changed_rows) AS changed_rows, CAST(NULL AS BIGINT) AS rows_like_this, CAST(NULL AS DATE) AS format_changed_on,
      CAST(NULL AS STRING) AS readable_as
    FROM per_file HAVING sum(new_rows) > 0
    UNION ALL
    SELECT
      f.place, f.source_file, f.batch_date, b.rows_in_file, f.new_rows, f.wrong_in_raw,
      f.right_in_raw, f.not_in_raw, f.copies_in_same_file, f.copies_from_another_file,
      f.copies_from_another_load, f.policy_not_sent, f.strange_policy_ids, b.times_loaded, b.load_run_ids,
      b.same_rows_in, b.rows_in_both, w.column_checked, w.raw_format, w.usual_format,
      f.changed_rows, w.rows_like_this, w.format_changed_on, w.readable_as
    FROM per_file f
    LEFT JOIN {{ops}}.dq_batches b
      ON b.run_id = f.run_id AND b.entity = 'claims' AND b.source_file = f.source_file
    LEFT JOIN written w ON w.source_file = f.source_file
    WHERE f.place <= 20
  )
  SELECT
    source_file, batch_date, rows_in_file, new_rows, wrong_in_raw, right_in_raw, not_in_raw,
    copies_in_same_file, copies_from_another_file, copies_from_another_load, policy_not_sent,
    strange_policy_ids, times_loaded, load_run_ids, same_rows_in, rows_in_both, column_checked, raw_format,
    usual_format, changed_rows, rows_like_this, format_changed_on, readable_as
  FROM lines ORDER BY place;
