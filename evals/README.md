# Evaluation

| Suite | Status |
|---|---|
| `rag` | Policy agent: 34 draft questions, with a place for the owner's five |
| `sql`, `triage` | Templates only |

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
and that every number and currency symbol in the claim also appears in the quote. A claim passes
only if both hold. The score is supported claims divided by all claims.

The figure check is strict, so a right claim with a calculated amount, or an amount from the
question, also fails.

For `premise_correction`, the judge compares the answer with the `correction` in the golden set.

The prompts are in [judges/](judges/).

**Do not rely on `faithfulness` yet.** It makes mistakes in both directions:

- **It accepts wrong answers.** It fails 8 of the 9 negative controls. The quote is real, but it does
  not prove the claim: the judge accepts "up to 50,000" as proof of "up to $50,000".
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

## Owner questions

Add them with `python scripts/add_owner_questions.py`, and score only them with
`python evals/run_evals.py rag --status OWNER`.

## Thresholds

None are set, and the CI eval gate is off. The repository owner will add them in
`evals/thresholds.yaml`. A proposal based on the draft baseline is in
[thresholds.proposed.yaml](thresholds.proposed.yaml); nothing reads it.
