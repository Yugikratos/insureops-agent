import pytest
import yaml
from pydantic import ValidationError

from agent.agents import analyst
from agent.agents.analyst import AnalystAnswer, SqlPlan
from tools import sql_catalog
from tools.run_readonly_sql import QueryFailed, QueryRejected, QueryResult
from tools.sql_catalog import GlossaryEntry, lookup_terms

TERMS = (
    GlossaryEntry(term="paid amount", definition="D1", metric_view="m", synonyms=["payout"]),
    GlossaryEntry(term="loss ratio", definition="D2", metric_view="m", synonyms=["GWP share"]),
)
RESULT = QueryResult(
    sql="SELECT 1 LIMIT 200", columns=["region", "n"], rows=[["North", 3]], row_count=1,
    truncated=False,
)  # fmt: skip


def plan(**changes):
    fields = {"definitions_used": ["paid amount"], "assumptions": [], "refused": False}
    return SqlPlan(**fields | {"reason": "", "sql": "SELECT 1"} | changes)


@pytest.fixture
def ask(monkeypatch):
    """Run the agent with canned plans and query outcomes. Returns the reply and the prompts."""

    def _ask(plans, outcomes=(RESULT,)):
        plans, outcomes, prompts = list(plans), list(outcomes), []

        def plan_sql(messages):
            prompts.append(list(messages))
            return plans.pop(0)

        def run(sql):
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(analyst, "lookup_terms", lambda q: lookup_terms(q, TERMS))
        monkeypatch.setattr(analyst, "describe_gold_tables", lambda: "Table t: a INT")
        monkeypatch.setattr(analyst, "plan_sql", plan_sql)
        monkeypatch.setattr(analyst, "run_readonly_sql", run)
        monkeypatch.setattr(analyst, "write_answer", lambda question, result: "Three.")
        return analyst.run({"request": "What was the payout?"}), prompts

    return _ask


def test_answer_carries_sql_rows_and_definitions(ask):
    reply, prompts = ask([plan(assumptions=["All months"])])
    assert reply == {
        "answer": "Three.",
        "sql": "SELECT 1 LIMIT 200",
        "rows_used": [{"region": "North", "n": 3}],
        "definitions_used": ["paid amount"],
        "assumptions": ["All months"],
        "refused": False,
    }
    prompt = prompts[0][1][1]
    assert "D1" in prompt and "D2" not in prompt and "claims_metrics" in prompt


def test_definitions_not_in_the_glossary_are_dropped(ask):
    reply, _ = ask([plan(definitions_used=["made up", "paid amount", "paid amount"])])
    assert reply["definitions_used"] == ["paid amount"]


@pytest.mark.parametrize("error", [QueryFailed("no column x"), QueryRejected("Only SELECT")])
def test_one_retry_with_the_error_message(ask, error):
    reply, prompts = ask([plan(), plan()], [error, RESULT])
    assert reply["refused"] is False
    assert len(prompts) == 2 and str(error) in prompts[1][-1][1]


def test_gives_up_after_the_second_error(ask):
    reply, prompts = ask([plan(), plan()], [QueryFailed("first"), QueryFailed("second")])
    assert reply["refused"] and "second" in reply["answer"] and reply["sql"] == ""
    assert len(prompts) == 2


def test_cut_off_results_say_so(ask):
    reply, _ = ask([plan()], [RESULT.model_copy(update={"truncated": True})])
    assert reply["assumptions"] == [analyst.CUT_OFF]


def test_refusal_drops_terms_that_are_not_in_the_glossary(ask):
    used = ["made up", "paid amount"]
    reply, _ = ask([plan(refused=True, reason="R.", sql="", definitions_used=used)], [])
    assert reply["definitions_used"] == ["paid amount"]


def test_refusal_says_what_is_missing_and_runs_nothing(ask):
    reply, _ = ask([plan(refused=True, reason="No settlement dates.", sql="")], [])
    assert reply["refused"] and "No settlement dates." in reply["answer"]
    assert reply["rows_used"] == []


def test_a_refusal_cannot_carry_a_query():
    with pytest.raises(ValidationError):
        AnalystAnswer(
            answer="", sql="SELECT 1", rows_used=[], definitions_used=[], assumptions=[],
            refused=True,
        )  # fmt: skip


@pytest.mark.parametrize(
    ("question", "terms"),
    [("Total PAYOUT?", ["paid amount"]), ("Any payouts?", []), ("loss ratio, payout", None)],
)
def test_terms_match_whole_words_and_synonyms(question, terms):
    found = [t.term for t in lookup_terms(question, TERMS)]
    assert found == (terms if terms is not None else ["paid amount", "loss ratio"])


def test_glossary_points_at_real_metric_views_and_has_no_shared_synonyms():
    path = sql_catalog.METRIC_VIEWS.parent / "glossary.yaml"
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))
    views = {p.stem for p in sql_catalog.METRIC_VIEWS.glob("*.yaml")}
    phrases = [p.lower() for e in entries for p in [e["term"], *e["synonyms"]]]
    assert {e["metric_view"] for e in entries} <= views | {""}
    assert len(phrases) == len(set(phrases))
