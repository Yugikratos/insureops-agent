# Evaluation

Golden sets live in `golden/`, one file per agent. Entries marked `template: true` are skipped.

| Suite | Status |
|---|---|
| `rag` | 12 draft questions and a working runner |
| `sql`, `triage` | Templates only |

```powershell
python evals/run_evals.py rag
```

Results go to the MLflow experiment named in `config/rag.yml`: the three metrics, the answer to
every question, the prompt, and a trace per question.

## Draft metric definitions

| Metric | Counted over | A question passes when |
|---|---|---|
| Retrieval hit rate | Answerable questions | Every expected section is in the top 5 |
| Citation correctness | Answerable questions | Every expected section is cited |
| Refusal accuracy | All questions | The agent refused exactly when it should |

Citing extra sections is listed per question but not penalised. None of the metrics checks that the
wording of an answer is right.

The questions, these definitions and any pass thresholds are the repository owner's decision (see
`CLAUDE.md`). No thresholds are set.
