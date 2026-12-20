CREATE OR REPLACE FUNCTION {{catalog}}.{{schema}}.get_dq_failures(
  since_hours INT COMMENT 'How many hours back to look'
)
RETURNS TABLE (
  dataset STRING, rule STRING, passed_records BIGINT, failed_records BIGINT, update_id STRING
)
COMMENT 'Lists data-quality rules that failed in recent pipeline updates.'
RETURN
  -- TODO: read flow_progress events from pipeline_event_log
  SELECT
    CAST(NULL AS STRING), CAST(NULL AS STRING), CAST(NULL AS BIGINT), CAST(NULL AS BIGINT),
    CAST(NULL AS STRING)
  WHERE false;
