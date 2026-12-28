from collections import Counter

import pytest
import yaml
from deploy_tools import function_statements

import dq_rules
from generator.scenarios import (
    DAYS,
    LAST,
    NOT_ENOUGH,
    SCENARIOS,
    answers,
    build,
    write,
)
from run_evals import GOLDEN, load_cases
from tools.run_readonly_sql import DIALECT

BY_KEY = {s.key: s for s in SCENARIOS}
CAUSES = {
    "late_reference_file",
    "file_sent_twice",
    "load_repeated_without_cleanup",
    "source_format_changed",
    "incomplete_file",
    "own_code_change",
}
ROOT = GOLDEN.parents[1]


def claims(key, name="claims.csv", day=LAST):
    return build(BY_KEY[key])[("claims", day, name)]


def test_every_cause_has_two_cases_and_two_cases_must_be_refused():
    golden = Counter(s.root_cause for s in SCENARIOS if not s.development)
    assert golden == {**dict.fromkeys(CAUSES, 2), NOT_ENOUGH: 2}
    rules = {*dq_rules.CLAIMS_DROP, *dq_rules.CLAIMS_WARN, dq_rules.BATCH_ROW_COUNT_RULE}
    assert {s.failed_rule for s in SCENARIOS} <= rules


def test_golden_file_matches_the_scenarios_and_leaves_out_development_ones():
    assert load_cases("triage") == answers()
    development = {s.run_id for s in SCENARIOS if s.development}
    assert not development & {c["run_id"] for c in answers()}
    assert len({s.run_id for s in SCENARIOS}) == len(SCENARIOS)


def test_nothing_the_agent_sees_names_the_cause(tmp_path):
    for scenario in SCENARIOS:
        write(scenario, tmp_path)
    visible = " ".join(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")).lower()
    for word in ("late", "twice", "restart", "format", "short", "release", "mixed", "few"):
        assert word not in visible


def test_scenarios_are_reproducible():
    assert build(BY_KEY["twice-1"]) == build(BY_KEY["twice-1"])


def test_late_file_is_missing_only_on_the_last_day():
    batches = build(BY_KEY["late-1"])
    assert ("policies", LAST, "policies.csv") not in batches
    assert len(batches) == DAYS * 3 - 1


def test_file_sent_twice_is_an_exact_copy():
    assert claims("twice-1") == claims("twice-1", "claims_2.csv")


def test_format_change_only_touches_one_column_from_one_day():
    assert all(r["loss_date"][2] == "/" for r in claims("format-1"))
    earlier = claims("format-1", day=LAST.replace(day=LAST.day - 1))
    assert all(hasattr(r["loss_date"], "year") for r in earlier)
    assert all("," in r["claim_amount"] for r in claims("format-2"))


def test_short_file_is_far_below_usual():
    assert len(claims("short-1")) < dq_rules.MIN_SHARE_OF_USUAL_ROWS * 150


@pytest.mark.parametrize("key", ["few-1", "dev-few"])
def test_too_few_rows_stays_below_a_pattern(key):
    assert 0 < sum(r["policy_id"] is None for r in claims(key)) < 5


def test_function_files_are_filled_in_and_create_only_functions():
    import sqlglot

    statements = function_statements(ROOT / "tools", "cat.tools", "cat.dev_ops")
    assert set(statements) == {
        "get_dq_failures",
        "profile_batches",
        "sample_bad_rows",
        "trace_lineage",
    }
    for name, sql in statements.items():
        assert "{{" not in sql and sql.startswith(f"CREATE OR REPLACE FUNCTION cat.tools.{name}(")
        body = sql.split("\nRETURN\n", 1)[1]
        (query,) = sqlglot.parse(body, read=DIALECT)
        assert query.key in {"select", "union"}, name


def test_job_files_are_valid_yaml():
    jobs = yaml.safe_load((ROOT / "resources" / "job.yml").read_text(encoding="utf-8"))
    tasks = jobs["resources"]["jobs"]["daily_batch"]["tasks"]
    assert [t["task_key"] for t in tasks] == ["generate", "pipeline", "evidence"]
