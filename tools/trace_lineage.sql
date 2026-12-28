CREATE OR REPLACE FUNCTION {{tools}}.trace_lineage(
  table_name STRING COMMENT 'Full table name: catalog.schema.table'
)
RETURNS TABLE (status STRING, direction STRING, depth INT, table_name STRING)
COMMENT 'Lists the tables that feed a table (upstream) and that are built from it (downstream), up to three steps away, from Unity Catalog lineage. If nothing is recorded, the status is lineage not available yet, which does not mean that the table has no upstream.'
RETURN
  WITH edges AS (
    SELECT DISTINCT source_table_full_name AS source, target_table_full_name AS target
    FROM system.access.table_lineage
    WHERE source_table_full_name IS NOT NULL AND target_table_full_name IS NOT NULL
      AND source_table_full_name <> target_table_full_name
      AND startswith(source_table_full_name, '{{prefix}}')
      AND startswith(target_table_full_name, '{{prefix}}')
      AND NOT contains(source_table_full_name, '.__') AND NOT contains(target_table_full_name, '.__')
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
