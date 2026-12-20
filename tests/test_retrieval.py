import pytest

from agent import retrieval
from agent.retrieval import SearchQuery
from tools.search_policies import PolicyChunk

CHUNKS = [
    PolicyChunk(chunk_id=f"c{n}", doc="D", section=str(n), content=f"Text {n}", score=1 - n / 100)
    for n in range(10)
]


class FakeModel:
    """Returns a canned reply for each schema and records what it was asked."""

    def __init__(self, replies):
        self.replies, self.asked = replies, {}

    def with_structured_output(self, schema, method):
        self.schema = schema
        return self

    def invoke(self, messages):
        self.asked[self.schema] = messages[1][1]
        return self.replies[self.schema]


@pytest.fixture
def searches(monkeypatch):
    calls = []

    def search(query, top_k):
        calls.append((query, top_k))
        return CHUNKS[:top_k]

    monkeypatch.setattr(retrieval, "search_policies", search)
    return calls


@pytest.fixture
def use_model(monkeypatch):
    def _use(**replies):
        model = FakeModel({SearchQuery: SearchQuery(query=replies.get("query", "formal terms"))})
        monkeypatch.setattr(retrieval, "get_chat_model", lambda: model)
        return model

    return _use


def test_search_uses_the_rewritten_question(searches, use_model):
    model = use_model(query=" formal terms ")
    retrieval.retrieve("everyday words")
    assert model.asked[SearchQuery] == "everyday words"
    assert searches[0][0] == "formal terms"


def test_empty_rewrite_falls_back_to_the_question(searches, use_model):
    use_model(query="  ")
    retrieval.retrieve("everyday words")
    assert searches[0][0] == "everyday words"
