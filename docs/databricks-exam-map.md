# Data Engineer Associate exam map

How Phase 1 lines up with the seven domains in the official
[August 2026 exam guide](https://www.databricks.com/sites/default/files/2026-10/Databricks-Certified-Data-Engineer-Associate-Exam-Guide-August-2026.pdf).
"Covered" means there is working code here to study, not that the domain is fully learned.

| # | Domain | Weight | Phase 1 coverage |
|---|---|---|---|
| 1 | Databricks Intelligence Platform | 6% | Partial |
| 2 | Data Ingestion and Loading | 21% | Partial |
| 3 | Data Transformation and Modeling | 22% | Strong |
| 4 | Working with Lakeflow Jobs | 16% | Partial |
| 5 | Implementing CI/CD | 10% | Partial |
| 6 | Troubleshooting, Monitoring, and Optimization | 10% | Light |
| 7 | Governance and Security | 15% | Light |

The exam guide calls Asset Bundles "Declarative Automation Bundles". They are the same thing.

## 1. Databricks Intelligence Platform

- **Covered:** Unity Catalog schemas, tables and a volume; Delta tables; serverless compute.
- **Left:** Compare all-purpose, job, SQL warehouse and serverless compute on cost and limits.
  Free Edition has serverless only, so classic compute has to be studied from the docs.

## 2. Data Ingestion and Loading

- **Covered:** Incremental file loading with Auto Loader, schema evolution mode, rescued data and
  partition columns (`pipeline/transformations/bronze.py`).
- **Left:** `COPY INTO`; Lakeflow Connect standard and managed connectors; JDBC and REST ingestion;
  JSON and nested data; choosing between these methods.

## 3. Data Transformation and Modeling

- **Covered:** Type casting, inner and left joins, deduplication with a window function, aggregates,
  streaming tables and materialized views, and expectations that warn, drop or fail
  (`silver.py`, `gold.py`, `dq_rules.py`).
- **Left:** Broadcast and cross joins, union, exploding arrays, approximate distinct counts, plain
  views, and Spark tuning parameters.

## 4. Working with Lakeflow Jobs

- **Covered:** A two-task job with a dependency, parameters and a paused daily schedule
  (`resources/job.yml`).
- **Left:** Retries, if/else and for-each tasks; SQL, notebook and dashboard tasks; file arrival and
  table update triggers, and when to prefer them to a schedule.

## 5. Implementing CI/CD

- **Covered:** A bundle with variables and a dev target; validate, deploy and run from the CLI; a
  branch and PR workflow; lint and tests in GitHub Actions.
- **Left:** Test and prod targets with overrides; deployment from CI; Databricks Git folders in the
  workspace UI.

## 6. Troubleshooting, Monitoring, and Optimization

- **Covered:** The pipeline event log is published as a table and can be queried for rule results.
- **Left:** Run history and trends in the Jobs UI; skew, shuffle and spill in the Spark UI; liquid
  clustering and predictive optimization; cluster startup, library and memory failures.

## 7. Governance and Security

- **Covered:** Managed tables in a three-level namespace, table lineage, `GRANT` to a service
  principal with the least access it needs, and metric views.
- **Left:** Managed compared with external tables; `REVOKE` and `DENY`; column masks and row
  filters; ABAC policies. The fake customer emails and birth dates suit a masking exercise.

## Suggested next exercises

1. Add a column mask on `silver.customers.email` and a row filter by region (domain 7).
2. Load one batch with `COPY INTO` and compare it with Auto Loader (domain 2).
3. Add a retry, an if/else task and a file arrival trigger to the job (domain 4).
4. Add a `prod` target with its own variable values (domain 5).
