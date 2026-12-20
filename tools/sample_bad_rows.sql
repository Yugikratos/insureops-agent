CREATE OR REPLACE FUNCTION {{catalog}}.{{schema}}.sample_bad_rows(
  rule STRING COMMENT 'Name of the failed rule, such as policy_exists',
  max_rows INT COMMENT 'Largest number of rows to return'
)
RETURNS TABLE (claim_id STRING, policy_id STRING, failed_rules ARRAY<STRING>, source_file STRING)
COMMENT 'Returns example claims that failed a data-quality rule.'
RETURN
  -- TODO: read claims_quarantine, filtering failed_rules by rule
  SELECT
    CAST(NULL AS STRING), CAST(NULL AS STRING), CAST(NULL AS ARRAY<STRING>), CAST(NULL AS STRING)
  WHERE false;
