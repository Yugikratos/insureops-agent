# InsureOps Agent

A multi-agent assistant for an insurance data platform, built on Databricks Free Edition.

**Status:** The data layer, the Policy agent and the Analyst agent work. The supervisor graph is
built, but its routing decision is not written yet. The DataOps agent and the app are still stubs.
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

## Policy agent

The Policy agent answers from twelve policy documents, or refuses.

1. A job splits each document into one chunk per section and loads a Delta table. Only changed
   sections are updated, so only those are embedded again.
2. AI Search keeps an index in sync with that table, using Databricks-managed embeddings.
3. A small model rewrites the question into policy terms, because staff and documents use different
   words. Meanwhile, `search_policies` runs a hybrid (vector and keyword) search on the original.
4. The rewritten question is searched too, the results are merged, and the small model keeps the five
   sections that best answer the original question. If it fails, the main model takes over.
5. The model answers using only those sections and lists the chunk IDs it relied on.
6. Code checks each ID against what was retrieved and fills in the document and section names.
   An answer with no valid citation becomes a refusal.
7. If the documents cover only part of a question, the agent answers that part and lists the rest
   in `missing_info`.

Each step is traced in MLflow with its chunk IDs. Index and endpoint names are set in
[config/rag.yml](config/rag.yml).

## Analyst agent

The Analyst answers questions about claims figures, or refuses when the data is not there.

1. It looks up business terms from the question in a glossary table, so "overpaid" means claim
   leakage and "claims cost" means the paid amount.
2. The model writes one query. Metric views hold the agreed definitions of claim count, paid amount,
   claim leakage and loss ratio, so it uses those before plain tables.
3. `run_readonly_sql` checks the query and runs it as an identity that can only read gold.
4. If the query fails, the model gets the error and one more try.
5. The model answers from the rows. The reply includes the SQL, the rows, the definitions used and
   any assumptions.

The metric views and glossary are defined in [semantic/](semantic/).

## Evaluation

The Policy agent is scored on 34 draft questions written by Claude Code and five questions written
by the repository owner. The owner's questions are a fairer test, because the system was not
tuned on them. Details are in [evals/README.md](evals/README.md).

| Metric | Drafts (34) | Owner (5) | CI gate minimum |
|---|---|---|---|
| `retrieval_hit_at_5` | 0.97 | 1.00 | 0.93 |
| `citation_precision` | 0.98 | 0.88 | 0.95 |
| `citation_recall` | 0.98 | 0.75 | 0.95 |
| `faithfulness` | 0.85 | 0.88 | report only |
| `grounded_numbers` | 0.88 | 1.00 | 0.83 |
| `refusal_accuracy` | 1.00 | 1.00 | 0.97 |
| `partial_answer_accuracy` | 1.00 | 1.00 | report only |
| `premise_correction` | 1.00 | 1.00 | report only |
| `missing_info_flagged` | 0.97 | 1.00 | 0.93 |

Each metric covers only the questions it applies to, so the counts differ. The CI gate checks the
draft results recorded in [evals/results/](evals/results/), because CI cannot call Databricks.

**Faithfulness is report only.** The judge model agreed with the owner's labels on 7 of 10 answers.
In all three disagreements it passed an answer that the owner failed, so it is too lenient on
invented details. On nine answers known to be wrong, it scored six at 0.5 or less.

**Retrieval** (share of answerable draft questions where every needed section was found):

| Change | Hit rate |
|---|---|
| Hybrid search, top 5 | 0.81 |
| a. Title and section path on one line in each chunk | 0.81 |
| b. Rewrite the question into policy terms before searching | 0.90 |
| c. Retrieve 10, rerank to 5 | 0.97 |

**Latency** per question, including the answer:

| | Before | After |
|---|---|---|
| p50 | 19.2 s | 5.4 s |
| p95 | 28.8 s | 7.0 s |

Most of the gain came from reusing model clients instead of logging in again on every call. A
smaller model, Gemma 3 12B, now rewrites and reranks, and the main model takes over if it fails.

**Known limitations** (phase 4 work):

- **Under-citing on multi-document answers.** The agent often answers correctly but cites only one
  of the sections it needed. Citation recall on the owner's questions is 0.75.
- **Judge leniency.** The faithfulness judge passes some answers that add details the sources do not
  contain.

## Run it

You need Python 3.11 or later, the Databricks CLI and a Databricks workspace with Unity Catalog.

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest

databricks auth login --host <workspace-url> --profile insureops
$env:DATABRICKS_CONFIG_PROFILE = "insureops"
databricks bundle deploy
databricks bundle run daily_batch    # adds the next day's batch; use --params days=14 to add more
databricks bundle run policy_index   # chunks the policy documents and syncs the index
databricks bundle run semantic_layer # creates the metric views and loads the glossary
```

To commit, stage your files and use the helper. It refuses if lint, formatting or a fast test fails:

```powershell
python scripts/commit.py -m "Describe the change"
```

To run the agent evaluations:

```powershell
pip install -e ".[agent,evals]"
python evals/run_evals.py rag
python evals/run_evals.py sql
```

The Analyst needs a read-only identity first: see [tools/README.md](tools/README.md).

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
| [rag/](rag/) | Policy document chunking and index sync |
| [semantic/](semantic/) | Metric views and business glossary |
| [config/](config/) | Search, index, warehouse and schema names |
| [agent/](agent/) | Policy and Analyst agents, supervisor graph, model provider switch |
| [tools/](tools/) | Policy search, read-only SQL, and Unity Catalog function stubs |
| [app/](app/) | Streamlit app skeleton |
| [evals/](evals/) | Golden sets, metrics and the MLflow runner |
| [docs/](docs/) | Policy documents, workspace check, exam map |
