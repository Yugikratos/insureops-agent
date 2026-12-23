import mlflow
import pytest


@pytest.fixture(autouse=True, scope="session")
def no_tracing():
    """Unit tests must not write traces to disk or to a workspace."""
    mlflow.tracing.disable()
