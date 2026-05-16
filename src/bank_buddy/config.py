"""LLM + runtime configuration.

We support any OpenAI-compatible endpoint (OpenAI itself, Groq, Together,
Anyscale, Mistral, Ollama, vLLM, LiteLLM, …) plus Anthropic.

Selection precedence:
1. If `OPENAI_BASE_URL` is set → use ChatOpenAI pointed at that base URL.
   (Many providers accept a placeholder API key like "ollama" or "EMPTY".)
2. Else if `OPENAI_API_KEY` is set → use the official OpenAI API.
3. Else if `ANTHROPIC_API_KEY` is set → use Anthropic.

You can override the model name with `BANKBUDDY_MODEL`.
"""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel

load_dotenv()


def _default_model() -> str:
    """Pick a reasonable default if the user didn't set BANKBUDDY_MODEL."""
    if os.getenv("OPENAI_BASE_URL"):
        # Custom endpoint — we can't guess; force the user to be explicit.
        # Common values: "llama-3.1-70b-versatile" (Groq), "llama3:8b" (Ollama).
        return os.getenv("BANKBUDDY_MODEL") or "gpt-4o-mini"
    if os.getenv("OPENAI_API_KEY"):
        return "gpt-4o-mini"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "claude-sonnet-4-6"
    raise RuntimeError(
        "No LLM credentials found. Set OPENAI_API_KEY (+ optional "
        "OPENAI_BASE_URL for an OpenAI-compatible endpoint) or "
        "ANTHROPIC_API_KEY in .env"
    )


@lru_cache(maxsize=4)
def get_chat_model(temperature: float = 0.1) -> BaseChatModel:
    """Return a chat model. Cached so each agent reuses the same client."""
    model_name = os.getenv("BANKBUDDY_MODEL") or _default_model()

    base_url = os.getenv("OPENAI_BASE_URL")
    use_openai = bool(base_url) or bool(os.getenv("OPENAI_API_KEY"))

    if use_openai:
        from langchain_openai import ChatOpenAI

        # Many self-hosted endpoints don't require a real key; provide a
        # harmless placeholder so the SDK doesn't refuse to start.
        api_key = os.getenv("OPENAI_API_KEY") or "EMPTY"
        kwargs: dict = {
            "model": model_name,
            "temperature": temperature,
            "api_key": api_key,
        }
        if base_url:
            kwargs["base_url"] = base_url
        return ChatOpenAI(**kwargs)

    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(
        model_name=model_name,
        temperature=temperature,
        max_tokens_to_sample=2048,
        timeout=None,
        stop=None,
    )


# ── Other knobs ───────────────────────────────────────────────────────────────

CHECKPOINT_DB = os.getenv("BANKBUDDY_CHECKPOINT_DB", ".bankbuddy_checkpoint.sqlite")
