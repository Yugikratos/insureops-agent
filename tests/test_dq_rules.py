from dataclasses import fields

import dq_rules
from generator.config import IssueLimits


def test_every_injected_issue_has_a_claims_rule():
    claims_rules = dq_rules.CLAIMS_DROP | dq_rules.CLAIMS_WARN
    assert set(dq_rules.ISSUE_TO_RULE) == {f.name for f in fields(IssueLimits)}
    assert set(dq_rules.ISSUE_TO_RULE.values()) == set(claims_rules)


def test_rule_expressions():
    rules = {"a": "x > 0", "b": "y = 1"}
    assert dq_rules.all_pass(rules) == "(x > 0) AND (y = 1)"
    assert dq_rules.failed_rules(rules) == (
        "array_compact(array(CASE WHEN NOT (x > 0) THEN 'a' END, "
        "CASE WHEN NOT (y = 1) THEN 'b' END))"
    )
