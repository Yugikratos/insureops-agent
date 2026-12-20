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
| `grounded_numbers` | Answers containing a figure | 1 if every figure is accounted for |
| `refusal_accuracy` | All questions | 1 if the agent refused exactly when it should |
| `partial_answer_accuracy` | Partly answerable questions | 1 if it answered and filled in `missing_info` |
| `premise_correction` | False-premise questions | 1 if the answer corrects the false assumption |
| `missing_info_flagged` | Answerable questions | 1 unless a needed section was missed and not flagged |

### The judge

`faithfulness` and `premise_correction` use a judge model, `databricks-llama-4-maverick`. It is not
the agent's model, so it should not share the agent's blind spots. Qwen 3.5 122B was also tried, but
its structured output needs extra parsing code.

**Do not rely on `faithfulness` yet.** When this judge rescored the answers from the first
34-question run, it passed all of them, including one wrong answer and nine with an invented `$`.
Check it against human labels first, as described below.

For `faithfulness`, the judge splits the answer into claims and marks each as supported or not. Code
computes the score from those marks. Facts repeated from the question are not claims, and correcting
a false assumption counts as a supported claim.

For `premise_correction`, the judge compares the answer with the `correction` in the golden set.

The prompts are in [judges/](judges/).

### Checking the judge against a human

[judges/calibration.yaml](judges/calibration.yaml) holds ten answers from the first 34-question run.
Fill in each `human_label`, then run:

```powershell
python evals/judge_agreement.py
```

It reports how often the judge and the human agree, and explains each disagreement. Ten answers give
a rough picture, not a precise rate.

### How `grounded_numbers` works

It is plain code with no model. It compares numbers, currency symbols and names, and the unit after
a number. "Two years" matches "2 years", and "business days" does not match "days".

A number also passes if it is in the question, or if one step of +, -, x, / or percentage produces it
from two numbers in the cited chunks or the question. Currencies and units get no such allowance:
they must be in the cited chunks.

The arithmetic check can be too generous. If the chunks mention 10,000 and 50,000, an invented 60,000
passes because it is their sum.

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

## Thresholds

None are set, and the CI eval gate is off. The repository owner will add them in
`evals/thresholds.yaml`.
