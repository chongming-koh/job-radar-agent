"""
llm_client.py -- Thin wrapper over the OpenAI SDK pointed at OpenRouter.

OpenRouter exposes an OpenAI-compatible Chat Completions API, so we use the
openai SDK with a custom base_url. The orchestrator and the agents' own turns call
chat() here. Agent 1's batch calls run in parallel, so they use async_client() instead.
Both are wired the same way, in one place: OPENROUTER_BASE_URL below and
OPENROUTER_API_KEY from .env.
"""

import os
import time

from openai import AsyncOpenAI, OpenAI

from agents import usage_tracker
from agents.utils import get_logger, load_env

# One shared logger for all LLM traffic. get_logger writes to both stdout and the
# daily log file, so every request/response line shows on the terminal and is
# captured in logs/YYYY-MM-DD.log.
_logger = get_logger("llm")

# OpenRouter uses the OpenAI-compatible API format. Model names (passed per
# call) come from https://openrouter.ai/models -- e.g. "qwen/qwen3.6-plus".
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _api_key():
    """OPENROUTER_API_KEY from .env (raises if it is missing)."""
    load_env(["OPENROUTER_API_KEY"])
    return os.getenv("OPENROUTER_API_KEY")


def async_client():
    """A new async OpenRouter client, for calls made in parallel (Agent 1's batches).

    Open it with `async with async_client() as client:` so it is closed afterwards.
    Calls made through it skip chat(), so the caller records their usage itself.
    """
    return AsyncOpenAI(base_url=OPENROUTER_BASE_URL, api_key=_api_key())


class LLMClient:
    """One OpenRouter-backed chat client, shared across agents.

    Construct once; call chat() many times with whichever model an agent picks.
    Loads OPENROUTER_API_KEY from .env on construction (raises if missing).
    """

    def __init__(self):
        self._client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=_api_key())

    def chat(self, model, messages, tools=None, *, agent, **kwargs):
        """Call the Chat Completions API once and return the raw response.

        Returns the full response object so the caller can inspect
        choices[0].finish_reason and choices[0].message (content + tool_calls).
        tools is the optional JSON-schema tool list; omitted when None so the
        model simply replies in prose. agent is the caller's display name
        (e.g. "Orchestrator"); the call's time, tokens and cost are recorded
        under it by usage_tracker. Any extra OpenAI parameters (e.g.
        max_tokens, temperature) pass straight through via kwargs.
        """
        params = {"model": model, "messages": messages, **kwargs}
        if tools:
            params["tools"] = tools
        _logger.info(f"-> LLM request: model={model}")
        t0 = time.perf_counter()
        response = self._client.chat.completions.create(**params)
        seconds = time.perf_counter() - t0
        _logger.info(f"<- LLM response: model={model} in {seconds:.1f}s")
        usage_tracker.record(agent, model, response.usage, seconds)
        return response
