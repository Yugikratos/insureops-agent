"""Job task: create the AI Search index if it is missing, sync it, and wait until it is current."""

from __future__ import annotations

import argparse
import time

TIMEOUT_SECONDS = 45 * 60


def create_index(w, args) -> None:
    from databricks.sdk.service.vectorsearch import (
        DeltaSyncVectorIndexSpecRequest,
        EmbeddingSourceColumn,
        PipelineType,
        VectorIndexType,
    )

    w.vector_search_indexes.create_index(
        name=args.index,
        endpoint_name=args.endpoint,
        primary_key="chunk_id",
        index_type=VectorIndexType.DELTA_SYNC,
        delta_sync_index_spec=DeltaSyncVectorIndexSpecRequest(
            source_table=args.table,
            pipeline_type=PipelineType.TRIGGERED,
            embedding_source_columns=[
                EmbeddingSourceColumn(
                    name="content", embedding_model_endpoint_name=args.embedding_model
                )
            ],
        ),
    )


def wait_until(w, index: str, done, deadline: float) -> dict:
    """Poll the index until ``done(status)`` is true. Raise if it fails or takes too long."""
    last = None
    while time.monotonic() < deadline:
        status = w.api_client.do("GET", f"/api/2.0/vector-search/indexes/{index}")["status"]
        state = status.get("detailed_state", "")
        if state != last:
            print(f"{state}: {status.get('message', '')}", flush=True)
            last = state
        if "FAILED" in state:
            raise RuntimeError(f"Index sync failed: {status.get('message')}")
        if done(status):
            return status
        time.sleep(10)
    raise TimeoutError(f"Index was not ready in time. Last state: {last}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("--endpoint", "--table", "--index", "--embedding-model"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()

    from databricks.sdk import WorkspaceClient
    from databricks.sdk.errors import NotFound

    w = WorkspaceClient()
    deadline = time.monotonic() + TIMEOUT_SECONDS
    w.vector_search_endpoints.wait_get_endpoint_vector_search_endpoint_online(args.endpoint)
    try:
        w.vector_search_indexes.get_index(args.index)
        created = False
    except NotFound:
        create_index(w, args)  # The first sync starts on its own.
        created = True

    def ready(status: dict) -> bool:
        return bool(status.get("ready"))

    def current(status: dict) -> bool:
        return ready(status) and status.get("detailed_state") == "ONLINE_NO_PENDING_UPDATE"

    wait_until(w, args.index, ready, deadline)
    if not created:
        w.vector_search_indexes.sync_index(args.index)
        time.sleep(15)  # Give the sync time to register before checking for pending work.
    status = wait_until(w, args.index, current, deadline)
    print(f"{args.index}: {status.get('indexed_row_count')} rows indexed")


if __name__ == "__main__":
    main()
