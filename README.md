# InsureOps Agent

A multi-agent assistant for an insurance data platform, built on Databricks Free Edition.

**Status:** Phase 1 is done: the data layer runs, and the agents, tools, app and evals are stubs.
All data is synthetic and belongs to Quillmark Mutual, an invented insurer.

## The problem

Claims teams wait on analysts for simple numbers, and search long policy documents for one clause.
Data engineers lose hours when a quality check fails: they have to find the bad rows, trace them
upstream, work out the cause and write a fix.

This project gives each of those jobs to a specialised agent, with a person approving any fix.

## Architecture

```mermaid
flowchart TD
    gen[Synthetic data generator] --> vol[(Landing volume)]
    subgraph pipe[Lakeflow declarative pipeline]
        bronze[Bronze: raw batches] --> silver[Silver: validated records]
        silver --> gold[Gold: summary and leakage]
    end
    vol --> bronze
    pipe --> uc[Unity Catalog: tables, lineage, functions]
    docs[Policy documents] --> search[AI Search index]
    uc --> mcp[Managed MCP tools]
    mcp --> sup
    search --> sup
    subgraph agents[LangGraph]
        sup[Supervisor] --> analyst[Analyst: text-to-SQL]
        sup --> policy[Policy: cited answers]
        sup --> dataops[DataOps: failure triage]
    end
    agents --> app[Databricks App]
    agents --> mlflow[MLflow: tracing and evaluation]
```

## Runtime flows

**A user asks a question**

```mermaid
sequenceDiagram
    actor User
    participant App
    participant Supervisor
    participant Agent as Analyst or Policy
    participant Tools as UC functions or AI Search
    User->>App: Question
    App->>Supervisor: Request
    Supervisor->>Agent: Route
    Agent->>Tools: Read-only SQL or document search
    Tools-->>Agent: Rows or policy sections
    Agent-->>App: Answer with its SQL or citations
    App-->>User: Reply
```

**A data-quality check fails**

```mermaid
sequenceDiagram
    participant Pipeline
    participant DataOps
    participant UC as Unity Catalog
    participant App
    actor Engineer
    participant GitHub
    Pipeline->>DataOps: Failed expectation
    DataOps->>UC: Read failures, trace lineage, sample bad rows
    UC-->>DataOps: Evidence
    DataOps->>App: Root cause and proposed SQL fix
    App->>Engineer: Ask for approval
    alt Approved
        Engineer->>App: Approve
        App->>GitHub: Open an issue with the evidence and fix
    else Rejected
        Engineer->>App: Reject with a reason
    end
```

## Data quality

Each run adds the next day's batch. For each issue, the generator corrupts a random number of claims
up to a set limit, repeatable for a given date, and one rule must catch them.
Because the injected counts are known, they can be compared with what the pipeline reports.

| Injected issue | Rule on `silver.claims` | Action |
|---|---|---|
| Missing policy ID | `policy_id_present` | Drop, keep in quarantine |
| Duplicate claim | `claim_not_duplicate` | Drop, keep in quarantine |
| Loss date in the future | `loss_date_not_future` | Drop, keep in quarantine |
| Policy does not exist | `policy_exists` | Drop, keep in quarantine |
| Negative claim amount | `claim_amount_not_negative` | Keep and flag; left out of gold amounts |

A missing primary key stops the update.

## Run it

You need Python 3.11 or later, the Databricks CLI and a Databricks workspace with Unity Catalog.

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest

databricks auth login --host <workspace-url> --profile insureops
$env:DATABRICKS_CONFIG_PROFILE = "insureops"
databricks bundle deploy
databricks bundle run daily_batch
```

To write sample files locally instead:

```powershell
python data/generate.py --out data/out --book-start 2026-12-01 --days 14
```

## Layout

| Folder | Contents |
|---|---|
| [data/](data/) | Synthetic data generator |
| [pipeline/](pipeline/) | Bronze, silver and gold tables, and the quality rules |
| [resources/](resources/) | Bundle resources: schemas, volume, pipeline, job, app |
| [agent/](agent/) | Supervisor and agent stubs, model provider switch |
| [tools/](tools/) | Unity Catalog function stubs |
| [app/](app/) | Streamlit app skeleton |
| [evals/](evals/) | Golden set templates and runner stub |
| [docs/](docs/) | Policy documents, workspace check, exam map |
