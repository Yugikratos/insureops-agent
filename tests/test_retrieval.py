import pytest
from langchain_core.runnables import RunnableLambda

from agent import retrieval
from agent.retrieval import Ranking, SearchQuery
from tools.search_policies import PolicyChunk

CHUNKS = [
    PolicyChunk(chunk_id=f"c{n}", doc="D", section=str(n), content=f"Text {n}", score=1 - n / 100)
    for n in range(10)
]


class FakeModel:
    """Returns a canned reply for each schema and records what it was asked."""

    def __init__(self, replies):
        self.replies, self.asked = replies, {}

    def __call__(self, schema, system, user):
        self.asked[schema] = user
        return self.replies[schema]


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
        model = FakeModel(
            {
                SearchQuery: SearchQuery(query=replies.get("query", "formal terms")),
                Ranking: Ranking(chunk_ids=replies.get("ranking", [])),
            }
        )
        monkeypatch.setattr(retrieval, "ask_model", model)
        return model

    return _use


def test_both_the_original_and_rewritten_question_are_searched(searches, use_model):
    model = use_model(query=" formal terms ")
    retrieval.retrieve("everyday words")
    assert model.asked[SearchQuery] == "everyday words"
    assert sorted(searches) == [("everyday words", 10), ("formal terms", 10)]


def test_merge_prefers_chunks_found_by_both_searches():
    c0, c1, c2, c3 = CHUNKS[:4]
    merged = retrieval.merge([c0, c1, c2], [c3, c2])
    assert [c.chunk_id for c in merged] == ["c2", "c0", "c3", "c1"]
    assert len(retrieval.merge(CHUNKS[:6], CHUNKS[4:])) == 10


def test_empty_rewrite_falls_back_to_the_question(searches, use_model):
    use_model(query="  ")
    retrieval.retrieve("everyday words")
    assert {query for query, _ in searches} == {"everyday words"}


def test_rerank_keeps_the_best_five_of_ten(searches, use_model):
    model = use_model(ranking=["c9", "c3", "c7", "c1", "c8", "c0"])
    chunks = retrieval.retrieve("everyday words")

    assert [c.chunk_id for c in chunks] == ["c9", "c3", "c7", "c1", "c8"]
    prompt = model.asked[Ranking]
    assert "Question: everyday words" in prompt and "formal terms" not in prompt


def test_rerank_ignores_made_up_ids_and_fills_up_in_search_order(searches, use_model):
    use_model(ranking=["c5", "made-up", "c5"])
    chunks = retrieval.retrieve("q")
    assert [c.chunk_id for c in chunks] == ["c5", "c0", "c1", "c2", "c3"]


def test_short_result_lists_are_not_reranked(use_model):
    model = use_model()
    assert retrieval.rerank("q", CHUNKS[:4]) == CHUNKS[:4]
    assert Ranking not in model.asked


@pytest.mark.parametrize(("small_works", "expected"), [(True, "small"), (False, "main")])
def test_main_model_steps_in_when_the_small_one_fails(monkeypatch, small_works, expected):
    class Model:
        def __init__(self, name, works):
            self.name, self.works = name, works

        def with_structured_output(self, schema, method):
            return RunnableLambda(self.reply)

        def reply(self, messages):
            if not self.works:
                raise RuntimeError("429")
            return SearchQuery(query=self.name)

    def get_chat_model(settings, fail_fast=False):
        return Model("small", small_works) if fail_fast else Model("main", True)

    monkeypatch.setattr(retrieval, "get_chat_model", get_chat_model)
    assert retrieval.ask_model(SearchQuery, "system", "user").query == expected
