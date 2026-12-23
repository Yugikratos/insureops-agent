"""Checks the faithfulness judge on answers that are known to be wrong.

Slow: it calls the judge model, so it needs a Databricks login and the agent extra.
Run it with: pytest -m slow
"""

import pytest
import yaml

from judge_agreement import load_chunks
from scorers import JUDGES, judge_faithfulness

MAX_SCORE = 0.5
CONTROLS = yaml.safe_load((JUDGES / "negative_controls.yaml").read_text(encoding="utf-8"))


def test_controls_refer_to_real_chunks():
    known = load_chunks()
    assert len({c["id"] for c in CONTROLS}) == len(CONTROLS)
    for control in CONTROLS:
        assert control["why_wrong"] and set(control["chunk_ids"]) <= set(known)


@pytest.mark.slow
@pytest.mark.parametrize("control", CONTROLS, ids=lambda c: c["id"])
def test_judge_rejects_wrong_answer(control):
    chunks = load_chunks()
    checks = judge_faithfulness(
        control["question"], control["answer"], [chunks[i] for i in control["chunk_ids"]]
    )
    score = sum(c.supported for c in checks) / len(checks)
    accepted = [f"{c.claim} <- {c.quote}" for c in checks if c.supported]
    assert score <= MAX_SCORE, f"scored {score:.2f}; accepted: {accepted}"
