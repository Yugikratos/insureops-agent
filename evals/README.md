# Evaluation

| Suite | Status |
|---|---|
| `rag` | Policy agent: 34 draft questions, with a place for the owner's five |
| `sql`, `triage` | Templates only |

```powershell
python evals/run_evals.py rag
```

Results go to the MLflow experiment named in `config/rag.yml`. Each run logs the average of every
metric and how many questions it covers, the prompts, the question set, and `results.json` with
every answer, score and reason. Each question's trace also carries its scores.

## Metrics

A metric is averaged only over the questions it applies to.

| Metric | Applies to | Score |
|---|---|---|
| `retrieval_hit_at_5` | Answerable questions | 1 if every expected section is in the top 5 |
| `citation_precision` | Answerable questions with a citation | Share of cited sections that were expected |
| `citation_recall` | Answerable questions | Share of expected sections that were cited |
| `faithfulness` | Answers, not refusals | Share of claims supported by the retrieved chunks |
| `grounded_numbers` | Answers containing a figure | 1 if every figure is in the cited chunks |
| `refusal_accuracy` | All questions | 1 if the agent refused exactly when it should |
| `partial_answer_accuracy` | Partly answerable questions | 1 if it answered and filled in `missing_info` |

### How `faithfulness` works

A judge model, `databricks-gpt-oss-120b`, splits the answer into claims and marks each one as
supported or not. The score is computed in code from those marks. The prompt is
[judges/faithfulness.md](judges/faithfulness.md).

The agent uses the same model by default, so the judge may share its blind spots. In a trial, the
judge caught a wrong limit but accepted an invented `$`, although its prompt forbids that.

### How `grounded_numbers` works

It is plain code with no model. It compares numbers, currency symbols and names, and the unit after
a number. "Two years" matches "2 years", and "business days" does not match "days".

It is strict. These also fail, even when the answer is right:

- a figure worked out from others, such as 8,200 - 500 = 7,700
- a figure repeated from the question that is not in the cited chunks

## What is not measured

- Whether an answer to a false-premise question really corrects the premise. The expected correction
  is written in the golden set for a reviewer to check.
- Whether `missing_info` names the right thing, or is filled in when nothing is missing.

## Thresholds

None are set, and the CI eval gate is off. The repository owner will add them in
`evals/thresholds.yaml`.
