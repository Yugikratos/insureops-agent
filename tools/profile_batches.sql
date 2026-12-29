CREATE OR REPLACE FUNCTION {{tools}}.profile_batches(
  run_id STRING COMMENT 'A run ID, or latest for the newest real run'
)
RETURNS TABLE (
  entity STRING, batch_date DATE, source_file STRING, rows_in_file BIGINT, rows_loaded BIGINT,
  times_loaded BIGINT, load_run_ids STRING, same_rows_in STRING, rows_in_both BIGINT,
  usual_rows DOUBLE, good_batches BIGINT, size_status STRING, is_new_batch BOOLEAN
)
COMMENT 'Lists the source files of the last 14 batch dates in a run. rows_in_file is counted in the file itself or, if the file is no longer there, taken from one load of it. rows_loaded is what our raw table holds from the file, loaded by load_run_ids. same_rows_in is another file of the same source that holds rows_in_both of its rows. usual_rows is the median of the good batches before it (good_batches). size_status compares the whole batch with that: normal, low (under 80%), too low (under 50%), missing, or not enough history. A batch whose file never arrived has no source_file.'
RETURN
  SELECT
    entity, batch_date, source_file, rows_in_file, rows_loaded, times_loaded, load_run_ids,
    same_rows_in, rows_in_both, usual_rows, good_batches, size_status, is_new_batch
  FROM (
    SELECT b.*, dense_rank() OVER (ORDER BY b.batch_date DESC) AS place
    FROM {{ops}}.dq_batches b
    WHERE b.run_id = CASE WHEN profile_batches.run_id = 'latest'
      THEN (SELECT max_by(x.run_id, x.run_time) FROM {{ops}}.dq_runs x WHERE NOT x.simulated)
      ELSE profile_batches.run_id END
  )
  WHERE place <= 14
  ORDER BY batch_date DESC, entity, source_file;
