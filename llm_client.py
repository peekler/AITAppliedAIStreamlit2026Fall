

import os
import time
from typing import Iterator

from dotenv import load_dotenv
from openai import OpenAI

from logger import log_call

load_dotenv()

PROVIDERS = {
    "ollama": dict(base_url="http://localhost:11434/v1", api_key="ollama",
                   model=os.getenv("OLLAMA_MODEL", "gemma3:4b")),
    "openai": dict(base_url=None, api_key=os.getenv("OPENAI_API_KEY"),
                   model=os.getenv("OPENAI_MODEL", "gpt-5-mini")),
    "gemini": dict(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                   api_key=os.getenv("GEMINI_API_KEY"),
                   model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash")),
}


def available_providers() -> list[str]:
    """Providers that have a key (Ollama needs none)."""
    return [name for name, cfg in PROVIDERS.items() if cfg["api_key"]]


def list_local_models() -> list[str]:
    """Names of the models installed in Ollama, or [] if Ollama is not running."""
    try:
        import ollama
        return [m["model"] for m in ollama.list()["models"]]
    except Exception:
        return []


def make_client(provider: str) -> OpenAI:
    cfg = PROVIDERS[provider]
    if not cfg["api_key"]:
        raise RuntimeError(f"No API key for {provider}: set it in .env or st.secrets")
    return OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"])


def chat(messages: list[dict], provider: str = "ollama", model: str | None = None,
         temperature: float = 0.7) -> str:
    client = make_client(provider)
    model = model or PROVIDERS[provider]["model"]
    start = time.perf_counter()
    response = client.chat.completions.create(model=model, messages=messages)
    usage = response.usage
    log_call(provider, model, time.perf_counter() - start,
             prompt_tokens=getattr(usage, "prompt_tokens", None),
             completion_tokens=getattr(usage, "completion_tokens", None))
    return response.choices[0].message.content


def stream(messages: list[dict], provider: str = "ollama", model: str | None = None,
           temperature: float = 0.7) -> Iterator[str]:
    """Yields text pieces; logs the call when the stream ends."""
    client = make_client(provider)
    model = model or PROVIDERS[provider]["model"]
    start = time.perf_counter()
    first_token_at = None
    n_pieces = 0
    try:
        for chunk in client.chat.completions.create(model=model, messages=messages, stream=True):
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                n_pieces += 1
                yield delta
    finally:
        log_call(provider, model, time.perf_counter() - start,
                 ttft=(first_token_at - start) if first_token_at else None,
                 pieces=n_pieces)
