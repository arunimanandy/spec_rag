"""Thin OpenAI chat wrapper that records token usage (for the cost metric)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from graphrag import config


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0

    def add(self, u) -> None:
        if u is None:
            return
        self.prompt_tokens += getattr(u, "prompt_tokens", 0) or 0
        self.completion_tokens += getattr(u, "completion_tokens", 0) or 0
        self.calls += 1

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def friendly_reason(e: Exception) -> str:
    """Plain-language cause of a provider error, without account IDs, keys or raw payloads."""
    t = str(e).lower()
    if ("413" in t or "too large" in t or "context length" in t or "context_length" in t
            or "maximum context" in t or "reduce your message size" in t):
        return "the request was larger than this model's limit"
    if "429" in t or "rate limit" in t or "rate_limit" in t or "quota" in t or "tokens per minute" in t:
        return "the provider's usage limit was reached (try again in a minute, or use a model with higher limits)"
    if "401" in t or "403" in t or "api key" in t or "api_key" in t or "unauthorized" in t:
        return "the API key was rejected (check Model & API key)"
    if "404" in t or ("model" in t and ("not found" in t or "does not exist" in t or "decommissioned" in t)):
        return "the selected model isn't available (pick another in Model & API key)"
    if "timeout" in t or "timed out" in t or "connection" in t or "connect" in t:
        return "the provider couldn't be reached"
    return "the language model returned an error"


@dataclass
class LLM:
    model: str = field(default_factory=config.llm_model)
    usage: Usage = field(default_factory=Usage)
    api_key: str | None = None        # None -> OPENAI_API_KEY env var, then settings.yml API_KEY
    base_url: str | None = None       # optional OpenAI-compatible endpoint (Azure proxy, local server)
    max_prompt_tokens: int = 24000    # request-size budget; small for free tiers (Groq: 8k tokens/min)
    max_output_tokens: int | None = None   # reply cap; providers count it against per-minute limits

    def __post_init__(self):
        from openai import OpenAI
        key = self.api_key or config.api_key()
        if not key:
            raise RuntimeError("No API key: add one in the app (Model & API key), "
                               "or set OPENAI_API_KEY / API_KEY in settings.yml")
        self.base_url = self.base_url or config.get("LLM_BASE_URL") or None
        self.client = OpenAI(api_key=key, base_url=self.base_url) if self.base_url else OpenAI(api_key=key)

    @property
    def key_hint(self) -> str:
        k = self.client.api_key or ""
        return f"…{k[-4:]}" if len(k) >= 8 else "set"

    def ping(self) -> str:
        """Cheapest possible round trip to confirm the key and model work."""
        msgs = [{"role": "user", "content": "ping"}]
        try:
            resp = self.client.chat.completions.create(model=self.model, max_tokens=1, messages=msgs)
        except Exception as e:
            if "max_tokens" not in str(e) and "max_completion_tokens" not in str(e):
                raise
            # reasoning models (o-series, gpt-oss on some hosts) need max_completion_tokens
            resp = self.client.chat.completions.create(model=self.model, max_completion_tokens=16, messages=msgs)
        self.usage.add(resp.usage)
        return resp.model

    def chat(self, system: str, user: str, json_mode: bool = False, temperature: float = 0.0) -> str:
        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        if self.max_output_tokens:
            kwargs["max_tokens"] = self.max_output_tokens
        resp = self.client.chat.completions.create(
            model=self.model, temperature=temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **kwargs)
        self.usage.add(resp.usage)
        return resp.choices[0].message.content or ""

    def chat_json(self, system: str, user: str) -> dict:
        """JSON reply. Some OpenAI-compatible providers (Gemini, Groq, local servers) reject
        `response_format`; then ask again in plain mode and extract the JSON object."""
        try:
            txt = self.chat(system, user, json_mode=True)
        except Exception:
            txt = self.chat(system + "\nReply with a single JSON object only.", user)
        try:
            return json.loads(txt)
        except json.JSONDecodeError:
            start, end = txt.find("{"), txt.rfind("}")
            if start >= 0 and end > start:
                try:
                    return json.loads(txt[start:end + 1])
                except json.JSONDecodeError:
                    pass
            return {}
