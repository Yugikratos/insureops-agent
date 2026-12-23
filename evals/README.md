# Evaluation

| Suite | Status |
|---|---|
| `rag` | Policy agent: 34 draft questions, with a place for the owner's five |
| `sql` | Analyst agent: 20 draft questions |
| `routing` | Supervisor: 20 draft cases. Cannot run until `route()` is written |
| `triage` | Template only |

```powershell
python evals/run_evals.py rag
python evals/run_evals.py rag --status OWNER   # only the owner's questions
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

- **It accepts wrong answers.** It agreed with the owner's labels on 7 of 10 answers, and all three
  disagreements were answers the owner failed and the judge passed. It scores 6 of the 9 negative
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

### Checking the judge against a human

[judges/calibration.yaml](judges/calibration.yaml) holds ten answers from the first 34-question run.
Label each answer with `python scripts/label_calibration.py`, then run:

```powershell
python evals/judge_agreement.py
```

It reports how often the judge and the human agree, and explains each disagreement. Ten answers give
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
python evals/compute_sql_expected.py   # after new data is loaded
python evals/run_evals.py sql
```

| Metric | Applies to | Score |
|---|---|---|
| `sql_result_match` | Answerable questions | 1 if the query's rows contain the expected result |
| `definition_used` | Answerable questions | 1 if every expected glossary term was used |
| `refusal_accuracy` | All questions | 1 if the agent refused exactly when it should |

`sql_result_match` compares result sets, never SQL text. Column names, column order, extra columns and
row order are ignored, except that ranking questions check the order. Numbers may differ by 0.01.

The expected results come from each question's `reference_sql`, run on the current data. They are
stored with the claim count, and the eval stops if the data has changed since.

## The routing suite

`routing_accuracy` is 1 when `route()` returns exactly the expected agents, in any order.

## Owner questions

Add them with `python scripts/add_owner_questions.py`, and score only them with
`python evals/run_evals.py rag --status OWNER`.

## Thresholds

[thresholds.yaml](thresholds.yaml) holds the minimums the owner approved, unchanged from
[thresholds.proposed.yaml](thresholds.proposed.yaml). `faithfulness`, `partial_answer_accuracy` and
`premise_correction` are report only.

CI has no Databricks login, so its eval gate does not run the eval. It checks the summary that the
last run saved in [results/](results/):

```powershell
python evals/check_thresholds.py
```

After running the eval, commit the updated file in `results/`. Running the eval in CI needs
Databricks credentials as repository secrets, which is future work.
