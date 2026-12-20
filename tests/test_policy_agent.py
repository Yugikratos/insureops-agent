import pytest
from pydantic import ValidationError

from agent.agents import policy
from agent.agents.policy import DraftAnswer, PolicyAnswer
from tools.search_policies import PolicyChunk

CHUNKS = [
    PolicyChunk(
        chunk_id=f"qm-x/{n}", doc=f"Doc {n}", section=f"{n}. S", content=f"T{n}", score=1 - n / 10
    )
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
        fields = {"chunk_ids": ["qm-x/1"], "refused": False, "answer": "Yes.", "missing_info": []}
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
        "missing_info": [],
        "refused": False,
        "retrieval_signal": {"top_score": 0.9, "supporting_chunks": 1},
    }
    assert model.schema is DraftAnswer
    user_message = model.messages[1][1]
    assert "T1" in user_message and "Is it covered?" in user_message


def test_made_up_and_repeated_citations_are_dropped(ask):
    result, _ = ask(chunk_ids=["qm-x/2", "qm-x/99", "qm-x/2"])
    assert [c["chunk_id"] for c in result["citations"]] == ["qm-x/2"]


def test_partial_answer_keeps_its_citation_and_lists_what_is_missing(ask):
    result, _ = ask(missing_info=["The refund date", " "])
    assert not result["refused"] and result["citations"]
    assert result["missing_info"] == ["The refund date"]


def test_model_is_not_asked_for_the_retrieval_signal():
    assert set(DraftAnswer.model_fields) == {"chunk_ids", "refused", "answer", "missing_info"}


@pytest.mark.parametrize("draft", [{"chunk_ids": ["qm-x/99"]}, {"chunk_ids": []}, {"answer": " "}])
def test_answer_without_support_becomes_a_refusal(ask, draft):
    result, _ = ask(**draft)
    assert result["refused"] and result["citations"] == [] and result["answer"] == policy.REFUSAL


def test_refusal_discards_any_text_and_citations_from_the_model(ask):
    result, _ = ask(refused=True, answer="Probably 5%.", missing_info=["Maybe 5%"])
    assert result["refused"] and result["citations"] == [] and result["answer"] == policy.REFUSAL
    assert result["missing_info"] == []
    assert result["retrieval_signal"] == {"top_score": 0.9, "supporting_chunks": 0}


def test_model_is_not_called_when_nothing_is_retrieved(ask):
    result, model = ask(chunks=[])
    assert result["refused"]
    assert result["retrieval_signal"] == {"top_score": None, "supporting_chunks": 0}
    assert model.messages is None


@pytest.mark.parametrize(
    "fields",
    [
        {"refused": False, "citations": []},
        {"refused": True, "citations": [{"doc": "D", "section": "S", "chunk_id": "c"}]},
        {"refused": False, "citations": [], "missing_info": ["All of it"]},
    ],
)
def test_schema_rejects_inconsistent_answers(fields):
    with pytest.raises(ValidationError):
        PolicyAnswer(
            **{
                "answer": "A",
                "missing_info": [],
                "retrieval_signal": {"top_score": 1, "supporting_chunks": 1},
            }
            | fields
        )
