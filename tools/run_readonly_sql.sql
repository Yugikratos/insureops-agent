CREATE OR REPLACE FUNCTION {{catalog}}.{{schema}}.run_readonly_sql(
  query STRING COMMENT 'A single SELECT statement against the gold schema'
)
RETURNS TABLE (result_json STRING)
COMMENT 'Runs a read-only query and returns each row as JSON.'
RETURN
  -- TODO: SQL functions cannot run query text. See tools/README.md for the options.
  SELECT CAST(NULL AS STRING)
  WHERE false;
