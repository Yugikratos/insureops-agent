import pytest
from pydantic import ValidationError

from agent.agents import policy
from agent.agents.policy import DraftAnswer, PolicyAnswer
from tools.search_policies import PolicyChunk

CHUNKS = [
    PolicyChunk(chunk_id=f"qm-x/{n}", doc=f"Doc {n}", section=f"{n}. S", content=f"T{n}", score=1)
    for n in (1, 2)
]


class FakeModel:
    def __init__(self, draft):
        self.draft, self.messages, self.schema = draft, None, None

    def with_structured_output(self, schema, method):
        self.schema = schema
        return self

    def invoke(self, messages):
        self.messages = messages
        return self.draft


@pytest.fixture
def ask(monkeypatch):
    def _ask(chunks=CHUNKS, **draft):
        fields = {"chunk_ids": ["qm-x/1"], "refused": False, "answer": "Yes.", "confidence": "high"}
        model = FakeModel(DraftAnswer(**fields | draft))
        monkeypatch.setattr(policy, "search_policies", lambda question, top_k: chunks)
        monkeypatch.setattr(policy, "get_chat_model", lambda settings: model)
        return policy.run({"request": "Is it covered?"}), model

    return _ask


def test_answer_has_citations_filled_from_the_retrieved_chunk(ask):
    result, model = ask()
    assert result == {
        "answer": "Yes.",
        "citations": [{"doc": "Doc 1", "section": "1. S", "chunk_id": "qm-x/1"}],
        "confidence": "high",
        "refused": False,
    }
    assert model.schema is DraftAnswer
    user_message = model.messages[1][1]
    assert "T1" in user_message and "Is it covered?" in user_message


def test_made_up_and_repeated_citations_are_dropped(ask):
    result, _ = ask(chunk_ids=["qm-x/2", "qm-x/99", "qm-x/2"])
    assert [c["chunk_id"] for c in result["citations"]] == ["qm-x/2"]


@pytest.mark.parametrize("draft", [{"chunk_ids": ["qm-x/99"]}, {"chunk_ids": []}, {"answer": " "}])
def test_answer_without_support_becomes_a_refusal(ask, draft):
    result, _ = ask(**draft)
    assert result["refused"] and result["citations"] == [] and result["answer"] == policy.REFUSAL


def test_refusal_discards_any_text_and_citations_from_the_model(ask):
    result, _ = ask(refused=True, answer="Probably 5%.")
    assert result["refused"] and result["citations"] == [] and result["answer"] == policy.REFUSAL


def test_model_is_not_called_when_nothing_is_retrieved(ask):
    result, model = ask(chunks=[])
    assert result["refused"]
    assert model.messages is None


@pytest.mark.parametrize(
    "fields",
    [
        {"refused": False, "citations": []},
        {"refused": True, "citations": [{"doc": "D", "section": "S", "chunk_id": "c"}]},
        {"refused": True, "citations": [], "confidence": "certain"},
    ],
)
def test_schema_rejects_inconsistent_answers(fields):
    with pytest.raises(ValidationError):
        PolicyAnswer(**{"answer": "A", "confidence": "high"} | fields)
