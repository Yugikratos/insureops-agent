# Evaluation

| Suite | Status |
|---|---|
| `rag` | Policy agent: 34 draft questions, and five OWNER questions drafted with AI assistance and reviewed by the owner |
| `sql` | Analyst agent: 20 draft questions and five draft holdout questions |
| `routing` | Supervisor: 20 draft questions, with a marked place for the owner's |
| `triage` | DataOps agent: 14 development cases, and 12 held-out cases that the owner reviewed |

```powershell
python evals/run_evals.py rag
python evals/run_evals.py rag --status OWNER   # only the OWNER questions
```

Results go to the MLflow experiment named in `config/rag.yml`. Each run logs the average of every
metric and how many questions it covers, the prompts, the question set, and `results.json` with
every answer, score and reason. Each question's trace also carries its scores.

## Metrics

A metric is averaged only over the questions it applies to.

| Metric | Applies to | Score |
|---|---|---|
| `retrieval_hit_at_5` | Answerable questions | 1 if every expected section is in the top 5 |
| `citation_precision` | Answerable questions with a citation | Share of cited sections that were expected or acceptable |
| `citation_recall` | Answerable questions | Share of expected sections that were cited |
| `faithfulness` | Answers, not refusals | Share of claims supported by the retrieved chunks |
| `grounded_numbers` | Answers containing a figure | 1 if every figure is accounted for |
| `refusal_accuracy` | All questions | 1 if the agent refused exactly when it should |
| `partial_answer_accuracy` | Partly answerable questions | 1 if it answered and filled in `missing_info` |
| `premise_correction` | False-premise questions | 1 if the answer corrects the false assumption |
| `missing_info_flagged` | Answerable questions | 1 unless a needed section was missed and not flagged |

### The judge

`faithfulness` and `premise_correction` use a judge model, `databricks-llama-4-maverick`. It is not
the agent's model, so it should not share the agent's blind spots.

For `faithfulness`, the judge splits the answer into atomic claims and gives a verbatim quote for each
one, or no quote. Code then checks two things: that the quote is an exact part of a retrieved chunk,
and that the claim's figures are accounted for, by the same rule as `grounded_numbers` with the
quote as the cited text. A number may be in the quote, appear word for word in the question, or come
from a calculation the claim shows. A currency must be in the quote. A claim passes only if both
checks hold. The score is supported claims divided by all claims.

For `premise_correction`, the judge compares the answer with the `correction` in the golden set.

The prompts are in [judges/](judges/).

**`faithfulness` is report only.** It makes mistakes in both directions:

- **It accepts wrong answers.** It agreed with the calibration labels on 7 of 10 answers, and all three
  disagreements were answers labelled a fail that the judge passed. It scores 6 of the 9 negative
  controls at 0.5 or less. The figure check catches invented currencies, but not every invented
  detail.
- **It rejects right answers.** It sometimes shortens a quote with "..." or joins two passages, so the
  exact match fails.

### Negative controls

[judges/negative_controls.yaml](judges/negative_controls.yaml) holds nine answers that are known to be
wrong. The test fails if the judge scores any of them above 0.5:

```powershell
pytest -m slow
```

It calls the judge model, so normal test runs leave it out.

**Future work:** run these tests on a schedule in GitHub Actions. That needs Databricks credentials
stored as repository secrets, and has been left for later.

### Checking the judge against the calibration labels

[judges/calibration.yaml](judges/calibration.yaml) holds ten answers from the first 34-question run.
Their labels were set by the owner with AI assistance, using `python scripts/label_calibration.py`. To
compare the judge with them, run:

```powershell
python evals/judge_agreement.py
```

It reports how often the judge and the labels agree, and explains each disagreement. Ten answers give
a rough picture, not a precise rate.

### How `grounded_numbers` works

It is plain code with no model. It compares numbers, currency symbols and names, and the unit after
a number. "Two years" matches "2 years", and "business days" does not match "days".

A number also passes if it is in the question, or if the answer shows the calculation, as in "50% of
350,000 is 175,000". Each operand must appear word for word in the question, or be in a cited
chunk, and operands from chunks must all be in the same one. The trace records which operands came
from the question. Currencies and units must always
be in the cited chunks.

This is strict on purpose, so a right answer fails if it gives a result without its calculation.

The check knows clause references such as "QM-CL-01 2.1" and "section 2.1", but not a clause number
written after a chunk ID, such as "qm-cl-01/late-reporting 2.1". Those fail even when they are real.

### How `missing_info_flagged` works

It asks whether the agent noticed that search had failed. It passes when every needed section was
retrieved. If one was missed, it passes only when `missing_info` is filled in. A refusal has no
`missing_info`, so refusing after a failed search scores 0.

## What is not measured

- Whether `missing_info` names the right thing, or is filled in when nothing is missing.
- Performance on unseen questions. The search changes were chosen after reading failures in this
  golden set, so its scores are likely to be higher than for new questions.

## Testing one search change

```powershell
python evals/run_evals.py rag --retrieval-only --label my-change
```

This runs only the search steps and reports `retrieval_hit_at_5`.

## The sql suite

```powershell
python evals/compute_sql_expected.py   # after the data changes
python evals/run_evals.py sql
```

| Metric | Applies to | Score |
|---|---|---|
| `sql_result_match` | Answerable questions | 1 if the query's rows contain the expected result |
| `definition_used` | Answered questions, not refusals | 1 if every expected glossary term was used |
| `refusal_accuracy` | All questions | 1 if the agent refused exactly when it should |

`sql_result_match` compares result sets, never SQL text. Column names, column order, extra columns and
row order are ignored, except that ranking questions check the order. Numbers may differ by
0.005, which allows rounding to two decimals.

The expected results come from each question's `reference_sql`, run on the current data. They are
stored with a fingerprint of the data: the claim count, paid amount and written premium. The eval
stops if any of them has changed since.

**Holdout questions** are marked `holdout: true` in `golden/sql.yaml`. They were added after the last
prompt change, and are reported separately. Never use them to choose a prompt change: once a change
is based on them, they are no longer a holdout.

## The routing suite

```powershell
python evals/run_evals.py routing           # only route()
python evals/run_evals.py routing --graph   # the whole supervisor
```

`routing_accuracy` is 1 when `route()` returns exactly the expected agents, in any order. An empty
list means that the supervisor should refuse. There are 20 draft questions and no owner questions yet.
Once the owner adds some to `golden/routing.yaml`, they are reported separately. The definitions in
the routing prompt were drafted with AI assistance and approved by the repository owner.

With `--graph`, each question runs through the whole supervisor, to measure how long a user would
wait. DataOps questions are routed and scored but not run, because that agent saves proposals for
approval.

## The triage suite

```powershell
databricks bundle run triage_scenarios
python evals/run_evals.py triage --runs 3
```

Each case describes an incident as data, and a job produces its files and evidence. So the cause is known.
Run IDs give nothing away, and one incident contains rows that try to instruct the model. The agent is only
told which run to look at. Nothing is saved as a proposal.

| Set | Cases | Use |
|---|---|---|
| Development, [golden/triage.yaml](golden/triage.yaml) | 14, written by Claude Code: two for each cause, and two that must be refused | The agent was built and changed on these, so the scores show what works and not how good it is |
| Held-out, [golden/triage_heldout.yaml](golden/triage_heldout.yaml) | 12, written by a separate agent: one for each cause, and six that must be refused | Reviewed and approved by the owner on 2026-12-30. Used once, for three runs on the frozen commit `2120df5` |

The separate agent worked from [triage_case_brief.md](triage_case_brief.md) in a folder of its own, without the
code, prompts, scores or planned fixes. An earlier set was replaced before it was ever run, because its
author had seen the list of planned fixes.

Rules in code choose the cause, and the model can only agree or stop the answer. So these scores mostly measure
how well the rules cover an incident, not how well the model reasons. In the baseline the model chose the cause.

| Metric | Applies to | Score |
|---|---|---|
| `root_cause_accuracy` | Cases with a known cause | 1 if the failed check and the cause are both right |
| `upstream_table_accuracy` | Cases with a known cause | 1 if the earliest table where the fault can be seen is right |
| `evidence_validity` | Reports with claims | Share of claims whose files, dates, run IDs, names and figures all stand together in one row of the tool result they point to |
| `evidence_validity_answered` | Reports that name a cause | The same share, without the refusals |
| `correct_refusal` | All cases | 1 if the agent said "not enough evidence" exactly when it should, without offering a fix |

If a tool gives no answer even after several retries, or the model gives none, the report says "tool unavailable".
After three such cases in a row the suite stops, and the unfinished run is not recorded. Such an answer gets no
scores, and the results count it separately, because it says nothing about the agent. If the agent itself fails
with an error three times in a row, the answer is recorded as "no answer" and counts as wrong.

A report that names a cause without any claim scores 0 for `evidence_validity`. For each sentence that the agent
can write, the scorer knows which column every part must come from. Of any other sentence it checks only the
details, so one without a figure or name would pass. No metric covers the fixes, but the results show what
the trial of each proposed query counted.

`n` counts answers, not cases: 14 cases in three runs give 42.

For every answer, the results also record what the rules decided alone (`rules`), whether the model agreed,
stopped it or was not asked (`model`), and the final answer (`answers`). The model is asked only if the rules name a
cause. `right` says whether the rules alone and the final answer were right. `rules_and_model` counts how many wrong
and how many right answers the model stopped. A wrong cause that the model stops becomes a refusal, which is
still not the right answer if the incident has a known cause.

The tool server answers only about 20 calls in 11 minutes, so the runner spreads them out, and one run of the
development set takes about 45 minutes. With `--tools-once`, later runs reuse the tool answers of the first
one, which also saves most of the daily quota. The recorded evidence of an incident is fixed, so the agent
sees the same rows either way. The results say whether it was used. The rules always decide the same on
the same rows. So with `--tools-once`, the diagnosis can differ between runs only in the model's part. Proposed queries are still
tried again in every run, and an outage gives "tool unavailable".

Results are recorded only for committed code, with the commit, each run on its own and each case on its own:
`results/triage-DEV.json` and `results/triage-HELDOUT.json`. `results/triage-ALL.json` is the first scored run, from
before the fixes. It is the baseline and is never written again.

The results are saved after every run, so an error in a later one does not lose them. The held-out set runs
only with `--runs 3` and only once. The screen shows only case IDs and the types of errors. It runs only if every case is
marked `APPROVED`, as the owner decided on 2026-12-30, and all code is committed:

```powershell
databricks bundle deploy
databricks bundle run triage_scenarios --params set=heldout
python evals/run_evals.py triage --set heldout --runs 3
```

If the first run is stopped, nothing has been saved, so start the same command again. If a later one is stopped,
for example by the daily quota, add `--resume`: it adds only the missing runs and never repeats a finished one.
It needs the same code, model and options, but the partial results may be committed. A run that stopped
halfway starts again from its first case. `results/triage-HELDOUT-starts.txt` lists every start, also of runs that did not
finish.

To see what an incident looks like in the data:

```powershell
python evals/preview_incident.py evals/golden/triage.yaml triage-05
```

## OWNER questions

The five in `golden/rag.yaml` were drafted with AI assistance and reviewed by the owner. Add more with `python scripts/add_owner_questions.py`, and score only them with
`python evals/run_evals.py rag --status OWNER`.

## Thresholds

[thresholds.yaml](thresholds.yaml) holds the minimums the owner approved.
[thresholds.proposed.yaml](thresholds.proposed.yaml) records how each was set. `faithfulness`,
`partial_answer_accuracy` and `premise_correction` are report only. For `triage`, `evidence_validity` must
be 1.00 on the development set and on the held-out set. Its other scores are report
only.

CI has no Databricks login, so its eval gate does not run the eval. It checks the summary that the
last run saved in [results/](results/):

```powershell
python evals/check_thresholds.py
```

After running the eval, commit the updated file in `results/`. Running the eval in CI needs
Databricks credentials as repository secrets, which is future work.
