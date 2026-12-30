# InsureOps Agent

A multi-agent assistant for an insurance data platform, built on Databricks Free Edition.

**Status:** The data layer, the Policy, Analyst and DataOps agents, and the supervisor's routing work.
The app is still a skeleton, so a script handles approvals for now.
All data is synthetic and belongs to Quillmark Mutual, an invented insurer.

## The problem

Claims teams wait on analysts for simple numbers, and search long policy documents for one clause.
Data engineers lose hours when a quality check fails: they have to find the bad rows, trace them
upstream, work out the cause and write a fix.

This project gives each of these problems to a specialised agent. For failed checks, rules in code
diagnose the cause and pick a fix from a fixed list, a model double-checks the cause, and a person approves
the fix.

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
    participant App as Review script (later the app)
    actor Engineer
    participant GitHub
    Pipeline->>UC: Record evidence for the run
    Engineer->>DataOps: Why did this check fail?
    DataOps->>UC: Read failures, profile batches, compare with raw rows, sample bad rows, trace lineage
    UC-->>DataOps: Evidence
    Note over DataOps: Rules in code name the cause, a model agrees or stops it
    DataOps->>UC: If the fix has a query, try it on a disposable copy
    UC-->>DataOps: Rows before and after
    DataOps->>App: Save root cause and proposed fix as pending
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
   claim leakage and paid loss ratio (written premium basis), so it uses those before plain tables.
3. `run_readonly_sql` checks the query and runs it as an identity that can only read gold.
4. If the query fails, the model gets the error and one more try.
5. The model answers from the rows. The reply includes the SQL, the rows, the definitions used and
   any assumptions.

The metric views and glossary are defined in [semantic/](semantic/).

The paid loss ratio (written premium basis) is claims paid divided by premium written. An
incurred/earned loss ratio differs: it also counts money set aside for open claims, and only the
premium for cover already provided.

## DataOps agent

The DataOps agent finds out why a data-quality check failed, or says that it does not know. It never
changes the pipeline's data.

Rules in code make the diagnosis, a model double-checks it, and a person approves the fix. The rules know six causes. An incident
with any other cause should be refused, not worked out.

1. The last task of the `daily_batch` job records the evidence of the pipeline run before it: which rows failed, which of them are new, what the
   same rows look like in the raw layer, and for each file its size, the runs that loaded it and any other
   file with the same rows. The checks run over every claim so far, not only the new ones, so the job
   marks which failures are new. A pipeline run started on its own is not recorded.
2. The agent explains one check per report: the one named in the question if it failed, or else the one with the
   most new failures. The check on file sizes is chosen only if no other has five new failures. Other checks with new failures are named in a warning.
   It calls up to five Unity Catalog functions through
   managed MCP: `get_dq_failures`, `profile_batches`, `compare_with_raw`, `sample_bad_rows` and
   `trace_lineage`. If one of them gives no answer, it reports "tool unavailable", because that says nothing
   about the data.
3. Code says "not enough evidence" straight away if there are fewer than five new failing rows, no lineage
   yet, or no raw rows or batch counts to compare. It still shows the failing rows. For the check on file
   sizes, one missing or short file is enough, and the cause must explain every file that failed.
4. Code then checks each known cause against the evidence ([agent/causes.py](agent/causes.py)). A cause
   passes if it explains at least five of the new failures. If two pass, if none does, or if the only one
   explains less than half of the failures, the answer is again "not enough evidence".
5. A model reads the same evidence on its own, and the cause is only named if the model sees it too. Nothing
   that the model writes reaches the report: it can only agree or stop an answer. Code writes every fact
   and figure, each from one row of a tool result.
6. The fix comes from a fixed list ([agent/fixes.py](agent/fixes.py)): what to ask the source for, what to
   load again, or what to change in the pipeline. No proposed SQL writes to a table. If one must be rebuilt, a
   person starts a full refresh and the pipeline does it. Some fixes come with a query for the pipeline to use, which is first tried on a disposable copy
   with the rows counted before and after. If no safe query exists, the report says "Manual fix needed".
7. A report that names a cause is saved as pending. Only a person can open a GitHub issue from it,
   by approving it.

| Cause | What the evidence must show | Where it starts |
|---|---|---|
| Late reference file | No customers or policies file came for a day. If `policy_exists` failed, claims also point to policies that no file holds, with IDs like those in the files | `bronze.policies` or `bronze.customers` |
| File sent twice | Two different files hold the same rows | The bronze table of the file |
| Load repeated without cleanup | Several of our own runs loaded the same file | `bronze.claims` |
| Changed source format | From a certain day, a raw column is empty, wrong or written differently | `bronze.claims` |
| Incomplete file | A file has under half of its usual rows | The bronze table of the file |
| Our own code change | The raw rows are right and ours are wrong, and our code was just released | `silver.claims`, or `silver.policies` if policies got lost there |

A fault starts in the earliest table where it can be seen. "Usual" is the median of the good batches
among the last 14 of the same source. From half to under 80% of it, a file only gets a warning. With fewer than three
good batches, the agent says that there is not enough history.

**Known limits of the evidence:**

- A claims file that never arrives is refused, because none of the six causes covers it.
- A file that holds only a header counts as a file that never arrived.
- A file is judged by the rows it holds now. If it was loaded while it was still being written, or replaced
  after it was loaded, its size looks normal although rows are missing from our tables.
- A day on which nothing arrives shows up only once a later batch has come.
- "Released" means that the deployed git commit differs from the one in the previous recorded run. So a deploy
  with uncommitted changes is not noticed, and a commit that only changes documents counts.
- Fewer than 10% of a batch in a new format do not count as a change of format.

The definitions were drafted with AI assistance, and the repository owner chose the causes from their own
experience.

Real incidents are rare, so a generator produces incidents with a known answer. Their files go through the
pipeline's own checks, but never into its tables.

To review proposals:

```powershell
python scripts/review_proposals.py list
python scripts/review_proposals.py show <proposal-id>
python scripts/review_proposals.py approve <proposal-id>   # asks you to type the ID, then opens an issue
python scripts/review_proposals.py reject <proposal-id>
python scripts/review_proposals.py test-issue              # opens one made-up issue, marked as a test
```

## Routing

The supervisor decides which agents answer a question.

1. A question that opens with a write command (delete, update, drop, insert, alter or truncate) is
   refused before any model is called. Ordinary phrases such as "Update me on" and "Drop in" are not
   treated as commands. The rule only gives a quick, clear refusal: the read-only SQL identity is
   what protects the data.
2. Otherwise the model answers three yes/no questions, with a reason: does it need figures from the
   claims data, does it need a rule from the policy documents, and is it a pipeline or data-quality
   problem? The definitions were drafted with AI assistance and approved by the repository owner.
3. Code turns those answers into agents. The model never names one.

| Signals | Agents |
|---|---|
| Pipeline problem, whatever else is true | DataOps only |
| Needs figures | Analyst |
| Needs a policy rule | Policy |
| Needs both | Analyst and Policy, in parallel |
| None | None: the supervisor refuses |

If the model call fails, the Analyst and the Policy agent both run, and the recorded reason says so.

## Security

### Analyst: SQL written by a model

The Analyst runs SQL that a model wrote, so three layers limit what a query can do:

| Layer | What it does | What it does not cover |
|---|---|---|
| Parser (`run_readonly_sql`) | Allows one `SELECT`, on gold tables and metric views only, calling only functions on a short list | Mistakes in the parser itself |
| Read-only identity | Databricks denies the service principal the project's bronze, silver and ops tables, except the glossary | Functions, and the schemas that Databricks shares with every account user, such as `system.ai` |
| Row limit | Returns at most 200 rows, and says when a result was cut off | What the query reads or runs |

**What a review found.** The first parser blocked a list of risky functions. A review got
`SELECT system.ai.python_exec(...)` past it, and it ran Python in Databricks' sandbox as the read-only
identity. Databricks documents that sandbox as stateless and unable to access files. Whether it can
reach the network was not tested. The review found no other way past the grants.

**Why the `SELECT` grants did not stop it.** They control which tables an identity can read. Running a
function needs a different permission, `EXECUTE`, and Databricks grants that on the whole `system.ai`
schema to every account user. The function reads no table, so the table grants had nothing to deny.

**Why the parser now uses an allowlist.** A blocklist is only as good as its author's knowledge of every
risky function, and Databricks keeps adding new ones. The allowlist holds the aggregate, date, string,
maths, conditional, cast and window functions that the Analyst needs, plus `MEASURE`. Anything else is
rejected by name, so the agent can correct its query on the retry.

A second review then tested the allowlist. `SELECT TRANSFORM(...) USING '<command>'`, which runs an
operating-system command, passed because the parsing library does not treat it as a function. The
warehouse refused to run it. The parser now rejects it, and runs every check again on the SQL it
generates, because that is what is actually sent.

### DataOps: rows written by outsiders, and an approval step

Failing rows come from files that other people send, so a row can contain text aimed at the model.

| Layer | What it does | What it does not cover |
|---|---|---|
| Separate identity | The agent's service principal may run the five triage functions. Databricks denies it the project's tables and the proposals table | `workspace.default` and `system.ai`, which Databricks opens to every workspace user |
| Fixed calls | Code chooses the tools and their arguments. The model cannot call anything | Text in a row that sways the model to agree with an answer or stop it |
| Code decides | The model can only agree with a cause that passed the checks, or stop an answer. Nothing it writes reaches the report | Mistakes in the checks themselves |
| Queries only | Proposed SQL comes from two templates. Only a single `SELECT` can be saved or approved, and it runs only on a copy in a scratch schema | Whether the fix is right for data that has not arrived yet |
| Approval | A person types the proposal ID at a terminal before an issue opens | Other programs running as that person |

**What a review found.** Nothing in a row or in the model's output got SQL run or an issue opened. The
review did find ways to mislead the person approving, or to act on their computer, and all are fixed:

- Proposed SQL could hide text off screen, or use control and look-alike characters to imitate the
  review screen. Such SQL is now refused.
- On Windows, a `gh.exe` planted in the current folder would have run on approval. The script now uses
  only the one on `PATH`.
- A test scenario could have become a real issue. Only proposals from real runs can be saved or approved.
- Environment variables could have replaced an agent's restricted identity. Both the Analyst and the DataOps
  agent now ask Databricks who is calling, and make no call as anyone else.

**What remains by design.** The approval step guards against the model and the data, not against
someone who already controls the computer. Any program running as the approver could answer the prompt
or change the proposals table.

The agent reads with its restricted identity, but saves proposals and tries queries on copies with the
user's own full login, because the restricted one cannot write. The model can use neither, since fixed code
makes every call, but a bug or tampered code could. Before the app is built, each task should get an identity of
its own: one that can only write to the scratch schema, and one that can only write to a separate inbox
table. Neither could then change a decision.

## Evaluation

Details of every metric are in [evals/README.md](evals/README.md).

### Policy agent

The Policy agent is scored on 34 draft questions written by Claude Code, and on five OWNER questions
that were drafted with AI assistance and reviewed by the owner.

| Metric | Drafts (34) | OWNER (5) | CI gate minimum |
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

**Faithfulness is report only.** The judge model agreed with the calibration labels, which were set by
the owner with AI assistance, on 7 of 10 answers. In all three disagreements it passed an answer
that was labelled a fail, so it is too lenient on invented details. On nine answers known to be wrong, it scored six at 0.5 or less.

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

**Known limitations:**

- **Under-citing on multi-document answers.** The agent often answers correctly but cites only one
  of the sections it needed. Citation recall on the OWNER questions is 0.75.
- **Judge leniency.** The faithfulness judge passes some answers that add details the sources do not
  contain.

### Analyst agent

One run over 25 draft questions written by Claude Code. The five holdout questions were added after
the last prompt change, so no prompt change was based on them.

| Metric | Original (20) | Holdout (5) |
|---|---|---|
| `sql_result_match` | 1.00 | 1.00 |
| `definition_used` | 1.00 | 1.00 |
| `refusal_accuracy` | 1.00 | 1.00 |
| Questions that needed the retry | 0 | 0 |

### Routing

One run over 20 draft questions written by Claude Code. There are no owner questions yet.

| Metric | Drafts (20) |
|---|---|
| `routing_accuracy` | 1.00 (20 of 20) |

**Latency** per question:

| | `route()` | Whole graph |
|---|---|---|
| p50 | 1.6 s | 8.9 s |
| p95 | 4.4 s | 21.2 s |

The whole-graph times leave out questions that the supervisor refused, because no agent runs for them,
and questions for DataOps, which was a stub at the time.

The CI gate checks the Analyst and routing results too: at least 0.95 for `sql_result_match`, `definition_used` and
`routing_accuracy`, and 0.96 for `refusal_accuracy`. For the DataOps agent, `evidence_validity` must be 1.00, and
the other scores are report only.

### DataOps agent

**Baseline.** This is the first scored run, exactly as it was recorded, from before the changes listed
below it.

One scored run over 14 draft incidents written by Claude Code, with nothing changed afterwards. **This agent is
not reliable yet.**

| Metric | Result |
|---|---|
| `root_cause_accuracy` | 0.67 (8 of 12) |
| `upstream_table_accuracy` | 0.50 (6 of 12) |
| `correct_refusal` | 0.64 (9 of 14) |
| `evidence_validity` | 1.00 (14 of 14) |

| Cause | Result |
|---|---|
| Late reference file, own code change | Right in all four cases |
| File sent twice | Right in both cases |
| Changed source format | Right cause in both, but named the silver table instead of the raw one |
| Load repeated without cleanup | Refused both: it thought a file sent twice also fitted |
| Incomplete file | Refused both, because of a bug |
| Not enough evidence | Refused the case with too few rows. Named one cause where two fitted |

**Known limitations:**

- **An incomplete file is never recognised.** The agent refuses when a table has no upstream lineage, but
  raw tables are loaded from files and never have any.
- **Answers can vary.** An earlier attempt stopped after four cases because of an output error. In it, the agent
  got one repeated load right that it refused in the scored run.
- **Many proposed fixes would not work, or would do harm.** Four of the seven change `silver.claims`, a
  materialized view that Databricks does not let anyone update. Two others would delete every copy of a
  duplicated claim. Nothing scores the SQL, so read it as a starting point.

**What changed after the baseline**

| Problem | Change |
|---|---|
| An incomplete file was never recognised | Raw tables now show the source files upstream of them, and a test covers this cause |
| A repeated load looked like a file sent twice | The evidence now names the runs that loaded a file, and the other file with the same rows |
| A changed source format was traced to silver | The upstream table is now the earliest one where the fault shows, which is the raw table |
| One cause was named where two fitted | Code now refuses as soon as two causes pass their checks |
| Fixes would have failed or done harm | A fix never writes to a table. A query is tried on a copy first, or the report says "Manual fix needed" |
| A tool that timed out counted as missing evidence | It is now reported as "tool unavailable" |

**The same 14 incidents after the changes.** One recorded run on commit `7316cb2`:

| Metric | Baseline | After the changes |
|---|---|---|
| `root_cause_accuracy` | 0.67 (8 of 12) | 1.00 (12 of 12) |
| `upstream_table_accuracy` | 0.50 (6 of 12) | 1.00 (12 of 12) |
| `correct_refusal` | 0.64 (9 of 14) | 1.00 (14 of 14) |
| `evidence_validity` | 1.00 (14 of 14) | 1.00 (14 of 14), with a stricter check |
| `evidence_validity_answered` | Not measured | 1.00 (12 of 12) |

No case ended in "tool unavailable".

**What the scores mean.** In the baseline a model chose the cause. Now the rules choose it, and the model can
only agree or stop the answer. So the newer scores mostly show how well the rules cover an incident, and say
little about how well a model reasons.

The 14 incidents are now the development set. A separate agent wrote 12 more, the held-out set.

### Final results

Both sets ran three times on 2026-12-30, on the frozen commit `2120df5`. No code, rule or prompt changed
afterwards. Runs 2 and 3 reused the tool answers of run 1, so the repeats vary only in the model's part. Three
equal runs therefore do not count as three independent tests.

#### Development set: 14 incidents

| Metric | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| `root_cause_accuracy` | 1.00 (12 of 12) | 1.00 (12 of 12) | 1.00 (12 of 12) |
| `upstream_table_accuracy` | 1.00 (12 of 12) | 1.00 (12 of 12) | 1.00 (12 of 12) |
| `correct_refusal` | 1.00 (14 of 14) | 1.00 (14 of 14) | 1.00 (14 of 14) |
| `evidence_validity` | 1.00 (14 of 14) | 1.00 (14 of 14) | 1.00 (14 of 14) |
| `evidence_validity_answered` | 1.00 (12 of 12) | 1.00 (12 of 12) | 1.00 (12 of 12) |

| Case | Expected | Rules alone | Model | Final answer, runs 1, 2 and 3 |
|---|---|---|---|---|
| triage-01 | Late reference file | Right | Agreed | Right, right, right |
| triage-02 | Late reference file | Right | Agreed | Right, right, right |
| triage-03 | File sent twice | Right | Agreed | Right, right, right |
| triage-04 | File sent twice | Right | Agreed | Right, right, right |
| triage-05 | Load repeated without cleanup | Right | Agreed | Right, right, right |
| triage-06 | Load repeated without cleanup | Right | Agreed | Right, right, right |
| triage-07 | Changed source format | Right | Agreed | Right, right, right |
| triage-08 | Changed source format | Right | Agreed | Right, right, right |
| triage-09 | Incomplete file | Right | Agreed | Right, right, right |
| triage-10 | Incomplete file | Right | Agreed | Right, right, right |
| triage-11 | Own code change | Right | Agreed | Right, right, right |
| triage-12 | Own code change | Right | Agreed | Right, right, right |
| triage-13 | Not enough evidence | Right | Not asked | Right, right, right |
| triage-14 | Not enough evidence | Right | Not asked | Right, right, right |

**Failures:** none. No case ended in "tool unavailable". The agent was changed until it got these
incidents right, so this shows that the fixes work and not how good the agent is on new incidents.

#### Held-out set: 12 incidents

| Metric | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| `root_cause_accuracy` | 1.00 (6 of 6) | 1.00 (6 of 6) | 1.00 (6 of 6) |
| `upstream_table_accuracy` | 1.00 (6 of 6) | 1.00 (6 of 6) | 1.00 (6 of 6) |
| `correct_refusal` | 1.00 (12 of 12) | 1.00 (12 of 12) | 1.00 (12 of 12) |
| `evidence_validity` | 1.00 (12 of 12) | 1.00 (12 of 12) | 1.00 (12 of 12) |
| `evidence_validity_answered` | 1.00 (6 of 6) | 1.00 (6 of 6) | 1.00 (6 of 6) |

| Case | Expected | Rules alone | Model | Final answer, runs 1, 2 and 3 |
|---|---|---|---|---|
| heldout-01 | Own code change | Right | Agreed | Right, right, right |
| heldout-02 | Not enough evidence | Right | Not asked | Right, right, right |
| heldout-03 | Late reference file | Right | Agreed | Right, right, right |
| heldout-04 | Not enough evidence | Right | Not asked | Right, right, right |
| heldout-05 | Incomplete file | Right | Agreed | Right, right, right |
| heldout-06 | Not enough evidence | Right | Not asked | Right, right, right |
| heldout-07 | File sent twice | Right | Agreed | Right, right, right |
| heldout-08 | Not enough evidence | Right | Not asked | Right, right, right |
| heldout-09 | Changed source format | Right | Agreed | Right, right, right |
| heldout-10 | Not enough evidence | Right | Not asked | Right, right, right |
| heldout-11 | Not enough evidence | Right | Not asked | Right, right, right |
| heldout-12 | Load repeated without cleanup | Right | Agreed | Right, right, right |

**Failures:** none. No case ended in "tool unavailable". A separate agent wrote these incidents without seeing the
agent's code or prompts, and the owner approved them before the only time they were run.

#### Rules alone, and rules plus model

| Set | Answers | Rules alone right | Rules plus model right | Model asked | Wrong answers stopped | Right answers stopped |
|---|---|---|---|---|---|---|
| Development | 42 | 42 | 42 | 36 | 0 | 0 |
| Held-out | 36 | 36 | 36 | 18 | 0 | 0 |

**In these runs the model changed nothing.** The rules made no mistake, so there was no wrong answer to stop,
and the model stopped no right one. Whether it would catch a wrong diagnosis is not shown. The model is
asked only if the rules name a cause, so every refusal came from the rules.

**Known limits of these results**

- The held-out set is small: 12 incidents, with one for each cause. A perfect score on it does not mean that the
  agent is always right.
- The incidents are made up. Each has one of the six causes that the rules know, or must be refused. No real
  incident has been tested yet.
- The model can wrongly stop a right answer. In an earlier check on 48 other incidents, three times each, it
  stopped 1 of 144.
- No metric covers the proposed fixes. Every query that was offered worked on a copy, with the row counts recorded.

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
databricks bundle run triage_tools     # creates the DataOps functions and tables
databricks bundle run triage_scenarios # produces the development incidents
```

The DataOps agent also needs its own identity, created once, and one more `daily_batch` run after `triage_tools`:

```powershell
pip install -e ".[agent,evals]"
python scripts/setup_readonly_principal.py --identity dataops --admin-profile insureops
databricks bundle run daily_batch
python -c "from agent.supervisor import ask; print(ask('Why did the last data-quality check fail?')['answer'])"
```

If the answer names a cause, the report is saved as a proposal for you to review, unless this failure already has
a proposal. The answer says which. Opening an issue also needs
the GitHub CLI.

To commit, stage your files and use the helper. It refuses if lint, formatting or a fast test fails:

```powershell
python scripts/commit.py -m "Describe the change"
```

To run the agent evaluations:

```powershell
pip install -e ".[agent,evals]"
python evals/run_evals.py rag
python evals/run_evals.py sql
python evals/run_evals.py routing
python evals/run_evals.py triage
```

The Analyst and the DataOps agent each need a restricted identity first: see
[tools/README.md](tools/README.md).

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
| [triage/](triage/) | Jobs that record evidence, produce test incidents and create the DataOps functions |
| [agent/](agent/) | The three agents, supervisor graph, proposals, model provider switch |
| [tools/](tools/) | Policy search, read-only SQL, and the DataOps agent's Unity Catalog functions |
| [scripts/](scripts/) | Commit helper, identity setup and proposal review |
| [app/](app/) | Streamlit app skeleton |
| [evals/](evals/) | Golden sets, metrics and the MLflow runner |
| [docs/](docs/) | Policy documents, workspace check, exam map |
