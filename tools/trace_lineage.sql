CREATE OR REPLACE FUNCTION {{tools}}.trace_lineage(
  run_id STRING COMMENT 'A run ID, or latest for the newest real run',
  table_name STRING COMMENT 'Full table name: catalog.schema.table'
)
RETURNS TABLE (status STRING, direction STRING, depth INT, table_name STRING)
COMMENT 'Lists the tables that feed a table (upstream) and that are built from it (downstream), up to three steps away, from Unity Catalog lineage as last recorded by the evidence job. A raw table has "source files" upstream. If nothing upstream is recorded, the status is lineage not available yet, which does not mean that the table has no upstream.'
RETURN
  -- The evidence job copies the links from the lineage system table, which is slow to read.
  WITH without_lineage AS (
    SELECT count(*) AS runs FROM {{ops}}.dq_runs r
    WHERE r.run_id = trace_lineage.run_id AND r.lineage_recorded = false
  ),
  edges AS (
    SELECT e.source_table AS source, e.target_table AS target
    FROM {{ops}}.table_lineage e JOIN without_lineage w ON w.runs = 0
  ),
  up1 AS (SELECT DISTINCT source AS t FROM edges WHERE target = trace_lineage.table_name),
  up2 AS (SELECT DISTINCT e.source AS t FROM edges e JOIN up1 ON e.target = up1.t),
  up3 AS (SELECT DISTINCT e.source AS t FROM edges e JOIN up2 ON e.target = up2.t),
  down1 AS (SELECT DISTINCT target AS t FROM edges WHERE source = trace_lineage.table_name),
  down2 AS (SELECT DISTINCT e.target AS t FROM edges e JOIN down1 ON e.source = down1.t),
  down3 AS (SELECT DISTINCT e.target AS t FROM edges e JOIN down2 ON e.source = down2.t),
  found AS (
    SELECT 'upstream' AS direction, 1 AS depth, t FROM up1
    UNION ALL SELECT 'upstream', 2, t FROM up2
    UNION ALL SELECT 'upstream', 3, t FROM up3
    UNION ALL SELECT 'downstream', 1, t FROM down1
    UNION ALL SELECT 'downstream', 2, t FROM down2
    UNION ALL SELECT 'downstream', 3, t FROM down3
  )
  SELECT 'ok', direction, min(depth), t FROM found GROUP BY direction, t
  UNION ALL
  SELECT 'lineage not available yet', NULL, NULL, trace_lineage.table_name
  WHERE NOT EXISTS (SELECT 1 FROM found WHERE direction = 'upstream');
