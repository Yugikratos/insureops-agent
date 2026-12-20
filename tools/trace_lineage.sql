CREATE OR REPLACE FUNCTION {{catalog}}.{{schema}}.trace_lineage(
  table_name STRING COMMENT 'Full table name: catalog.schema.table'
)
RETURNS TABLE (upstream_table STRING, downstream_table STRING, last_seen TIMESTAMP)
COMMENT 'Lists the tables that feed a table, from Unity Catalog lineage.'
RETURN
  -- TODO: read system.access.table_lineage
  SELECT CAST(NULL AS STRING), CAST(NULL AS STRING), CAST(NULL AS TIMESTAMP)
  WHERE false;
