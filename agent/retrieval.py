"""Find the policy sections for a question: rewrite it, then search."""

from __future__ import annotations

import mlflow
from mlflow.entities import SpanType
from pydantic import BaseModel, Field

from agent.llm import get_chat_model
from tools.search_policies import PolicyChunk, search_policies

TOP_K = 5

REWRITE_PROMPT = """\
You turn a question from insurance staff into a search query. The search covers the company's \
policy wordings, endorsements, claims procedures, authority limits, underwriting guidelines and \
policy administration rules.

Staff use everyday words and the documents use formal insurance terms. Replace the everyday words \
with the terms such documents would use, adding a close synonym where the exact term is uncertain.

- If the question asks for several things, include terms for each of them.
- Name the type of policy when the question makes it clear. Do not guess it otherwise.
- Keep product names and document codes. Leave out personal details.
- Do not answer the question, and do not add facts or rules.

Write one line of at most 30 words."""


class SearchQuery(BaseModel):
    query: str = Field(description="The search query, on one line")


def rewrite_query(question: str) -> str:
    """Put a question into policy terms. Falls back to the question if the model returns nothing."""
    with mlflow.start_span(name="rewrite_query", span_type=SpanType.CHAT_MODEL) as span:
        span.set_inputs({"system": REWRITE_PROMPT, "user": question})
        model = get_chat_model().with_structured_output(SearchQuery, method="json_schema")
        rewritten = model.invoke([("system", REWRITE_PROMPT), ("user", question)]).query.strip()
        query = rewritten or question
        span.set_attributes({"original_query": question, "rewritten_query": query})
        span.set_outputs({"query": query})
    return query


def retrieve(question: str) -> list[PolicyChunk]:
    """Return the best sections for a question, best first."""
    return search_policies(rewrite_query(question), TOP_K)
