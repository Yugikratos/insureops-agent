CREATE OR REPLACE FUNCTION {{tools}}.profile_batches(
  run_id STRING COMMENT 'A run ID, or latest for the newest real run'
)
RETURNS TABLE (
  entity STRING, batch_date DATE, source_file STRING, rows_in_file BIGINT, rows_loaded BIGINT,
  times_loaded BIGINT, distinct_ids BIGINT, usual_rows DOUBLE, is_new_batch BOOLEAN
)
COMMENT 'Lists the source files of the last 14 batch dates in a run. Compare rows_in_file with rows_loaded, and both with usual_rows, the median for a day. A batch whose file never arrived has no source_file and zero rows.'
RETURN
  SELECT
    b.entity, b.batch_date, b.source_file, b.rows_in_file, b.rows_loaded, b.times_loaded,
    b.distinct_ids, b.usual_rows, b.is_new_batch
  FROM {{ops}}.dq_batches b
  WHERE b.run_id = CASE WHEN profile_batches.run_id = 'latest'
    THEN (SELECT max_by(x.run_id, x.run_time) FROM {{ops}}.dq_runs x WHERE NOT x.simulated)
    ELSE profile_batches.run_id END
  QUALIFY dense_rank() OVER (ORDER BY b.batch_date DESC) <= 14
  ORDER BY b.batch_date DESC, b.entity, b.source_file;
