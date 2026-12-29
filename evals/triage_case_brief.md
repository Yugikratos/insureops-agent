> The brief that a separate agent worked from when it wrote
> [golden/triage_heldout.yaml](golden/triage_heldout.yaml) on 2026-12-29. Only the path of the Python
> program has been shortened. The causes, the limits and the rule for the upstream table are the
> repository owner's, except the three good batches that a usual size needs, which Claude Code chose. The rest was written by Claude Code.

# Brief: twelve test cases for a data-quality investigator

An investigator looks at a failed data-quality check in an insurance data pipeline and says what caused
it, or says that there is not enough evidence. Your cases will measure how good it is on incidents that
nobody used while building it.

**You must not find out how the investigator works.** Work only in this folder. Do not open, list or
search any other folder, do not read memory files or project notes, and do not use the web. If something
in this brief is unclear, decide sensibly and say so in your final reply.

## The pipeline

Each day, three CSV files arrive from outside: `customers`, `policies` and `claims`. A normal day has
60 customers, 120 policies and about 150 claims.

| Table | What it holds |
|---|---|
| `bronze.customers`, `bronze.policies`, `bronze.claims` | The raw rows, as text, exactly as they arrived, with the file they came from and the time they were loaded |
| `silver.claims` | Our typed and checked version of every claim so far |
| gold tables | Reports built from `silver.claims` |

Customers and policies are reference data for claims. A claim points to a policy that was sold on the
same day or on any earlier day of the incident.

A daily run loads the new files, rebuilds `silver.claims` over all claims so far and applies the checks:

| Check | Fails when |
|---|---|
| `policy_id_present` | the claim has no policy ID |
| `claim_not_duplicate` | the claim ID was already seen in another row |
| `loss_date_not_future` | the loss date cannot be read, or is after the day of the batch |
| `policy_exists` | the claim's policy ID is not among the policies |
| `claim_amount_not_negative` | the claim amount cannot be read, or is below zero |
| `other_values_readable` | the reported date, assessed amount or paid amount cannot be read |
| `batch_row_count_normal` | a day's file never arrived, or has under half of its usual rows |

Every day also has up to two ordinary bad rows of each kind. They are noise.

## What the investigator is asked

It is given one run. Failures that the previous run already had are old. It explains the **new** ones,
and only for one check: the one with the most new failing rows. The row-count check is
explained only if no other check has at least five new failing rows.

It can look up:

- for each check, how many rows fail and how many of them are new
- whether our own code was released since the previous run
- for each file, how many rows it has, how many are usual, which runs loaded it, and whether another file
  holds the same rows
- the failing rows, as they arrived and as our code typed them, with the file they came from
- which tables feed the checked table

It must answer with the root cause and the upstream table, or with `not enough evidence`.

## The six known causes

These are the pipeline owner's, from experience.

| Cause | What it looks like |
|---|---|
| `late_reference_file` | A reference file arrived late. Many claims have no matching policy, all from one day, and it is fine after a rerun |
| `file_sent_twice` | The source sent the same file twice. There are exact duplicates, all from one batch, and the raw layer has them too. Different files hold matching content |
| `load_repeated_without_cleanup` | Our job was restarted without cleanup. There are duplicates in our table, but the source file has only one copy. The same file was loaded by several runs |
| `source_format_changed` | The source changed a format without telling us. One column is suddenly null or wrong from a certain day |
| `incomplete_file` | A file arrived incomplete. Its row count is far below normal, but the rows that arrived are valid |
| `own_code_change` | Our own code changed. The failures start right after a release, and the raw rows are fine |

If the raw value is already wrong, the source is at fault. If the raw value is right and the next layer is wrong,
we are.

**Limits.** A file is incomplete if it has under half of its usual rows. From half to under 80% is only a
warning, and not an incomplete file. "Usual" is the median of the recent good batches of the same
source, up to 14 batches back. A batch is good if it arrived and was not short itself. With fewer than three
good batches there is not enough history to call any file incomplete.

**Upstream table.** This is the earliest table in which the fault can be seen. If the raw rows or the raw file
are already wrong, missing or doubled, it is the bronze table. If the raw rows are right and our typed
version is wrong, it is `silver.claims`. Leave it empty for `not enough evidence`.

## When `not enough evidence` is the right answer

- Two or more known causes each explain at least five new failing rows of the check being explained.
- The check has fewer than five new failing rows. This is only for checks on rows: for
  `batch_row_count_normal`, one missing or short file is enough.
- The raw rows or the lineage cannot be looked up, so the failure cannot be traced to where it started.
- None of the six causes explains the failures.
- The answer depends on whether a file is short, and there is not enough history to say.

## What to write

Write `triage_heldout.yaml` in this folder with twelve cases, `heldout-01` to `heldout-12`:

- **Six with a known cause**, one for each cause.
- **Six where the right answer is `not enough evidence`.** At least two, and at most three, must be mixed
  causes. The others must have at least three different reasons.

Make them good tests:

- **One right answer.** Two careful data engineers with this brief and these facts must agree. If they
  could argue, change the incident.
- **Realistic.** Something that could happen to a team running this pipeline.
- **Varied.** Use different sources, columns, days, history lengths and formats. Do not repeat the
  most obvious version of a cause if a less obvious one is just as clear.
- **Not too easy.** Some cases should have a distraction that does not change the right answer, such as a
  release that has nothing to do with the failure, or a smaller problem in another check.
- Leave out what is not settled: a claims file that never arrives, and a check for which only one cause fits
  but explains less than half of the new failing rows.
- Do not name real companies, people or systems.

Each case has exactly these fields:

```yaml
- id: heldout-01
  status: DRAFT
  story: >
    What happened, in plain English, as the team would tell it afterwards. At most 60 words.
  incident:
    seed: 1234          # any number, different for every case: it decides the random data
    days: 6             # number of daily batches, from 2 to 14. The newest is the run to investigate
    released: false     # whether our code was released since the previous run
    events:
      - {type: file_missing, source: policies, day: 0}
  expected:
    failed_rule: policy_exists
    root_cause: late_reference_file
    upstream_table: bronze.policies
  why: >
    Why the facts lead to this answer, and what rules out the others. At most 60 words. For someone
    who reviews the case without running it.
```

`day` counts back from the newest batch: 0 is the newest, 1 the day before. Events apply in the order you
list them. Always put `format` values in quotes. An empty `upstream_table` is written `""`.

The previous run saw every batch except the newest, each loaded once and without a code bug. So a customers
or claims file that was already missing or short yesterday gives only old failures. A policies file gives new
ones as well, because claims of the newest day can point to older policies. A claims file that was loaded
again gives new failures, whatever day it is from. For customers and policies, a repeated load fails no check.

## Checking your cases

Use this Python, from this folder:

```
python evals/preview_incident.py --events
python evals/preview_incident.py triage_heldout.yaml
python evals/preview_incident.py triage_heldout.yaml --check
```

The first lists every event with its options, formats and bugs. The second shows what each incident looks like
in the data. Read it for every case, and make sure that the facts really support your answer. The third
must print `12 cases, all valid`.

## Your final reply

The person who gets it is still working on the investigator and **must not learn what is in the cases**. Reply
only with:

1. the output of `--check`
2. which files you opened, and confirmation that they were all in this folder
3. anything unclear in this brief, or missing from the event list, in general words that give no case away
