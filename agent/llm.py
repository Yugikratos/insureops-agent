"""Chat model factory: a Databricks serving endpoint or the Claude API."""

from __future__ import annotations

from functools import cache

from agent.settings import LLMSettings


@cache
def get_chat_model(settings: LLMSettings, fail_fast: bool = False):
    """Return a LangChain chat model, reusing the client for the same settings.

    Building a Databricks client logs in again, which adds about four seconds to a call.
    With ``fail_fast`` a rate limit raises an error at once, instead of waiting a minute to retry.

    Claude Opus 5.5 rejects sampling parameters such as ``temperature`` and forced
    ``tool_choice``, so neither is set here. Use ``tool_choice="auto"`` when binding
    tools, and JSON-schema output rather than function calling for structured replies.
    """
    options = {"max_retries": 0} if fail_fast else {}
    if settings.provider == "databricks":
        from databricks_langchain import ChatDatabricks

        return ChatDatabricks(endpoint=settings.model, **options)

    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=settings.model, max_tokens=16_000, **options)
