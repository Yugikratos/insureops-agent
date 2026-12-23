"""Policy search tool backed by the AI Search index.

``search_policies`` takes and returns plain typed values, so an MCP server can register
it directly and the Policy agent can call it as a normal function.
"""

from __future__ import annotations

from functools import lru_cache

import mlflow
from mlflow.entities import Document, SpanType
from pydantic import BaseModel

from agent.settings import rag_settings

COLUMNS = ["chunk_id", "doc_title", "section_path", "content"]
MAX_RESULTS = 20


class PolicyChunk(BaseModel):
    chunk_id: str
    doc: str
    section: str
    content: str
    score: float


@lru_cache(maxsize=1)
def _indexes():
    from databricks.sdk import WorkspaceClient

    return WorkspaceClient().vector_search_indexes


def search_policies(query: str, top_k: int = 5) -> list[PolicyChunk]:
    """Search insurance policy, claims and underwriting documents.

    Returns the best-matching sections, best first. Each has its document title, section
    heading, chunk_id and full text. Use it for questions about cover, exclusions,
    deductibles, claims procedure, authority limits, underwriting rules or cancellation.

    Args:
        query: The question or keywords to search for.
        top_k: How many sections to return, from 1 to 20.
    """
    if not query.strip():
        raise ValueError("query must not be empty")
    if not 1 <= top_k <= MAX_RESULTS:
        raise ValueError(f"top_k must be between 1 and {MAX_RESULTS}")

    settings = rag_settings()
    with mlflow.start_span(name="search_policies", span_type=SpanType.RETRIEVER) as span:
        span.set_inputs({"query": query, "top_k": top_k})
        response = _indexes().query_index(
            index_name=settings.policy_index,
            columns=COLUMNS,
            query_text=query,
            query_type=settings.search_query_type,
            num_results=top_k,
        )
        rows = (response.result and response.result.data_array) or []
        # The score is always the last value, after the requested columns.
        chunks = [
            PolicyChunk(chunk_id=r[0], doc=r[1], section=r[2], content=r[3], score=r[-1])
            for r in rows
        ]
        span.set_attributes(
            {
                "chunk_ids": [c.chunk_id for c in chunks],
                "scores": [c.score for c in chunks],
                "query_type": settings.search_query_type,
            }
        )
        span.set_outputs(
            [
                Document(
                    page_content=c.content,
                    metadata={"doc_uri": c.chunk_id, "doc": c.doc, "section": c.section},
                    id=c.chunk_id,
                )
                for c in chunks
            ]
        )
    return chunks
