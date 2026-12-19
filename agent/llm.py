"""Chat client for any OpenAI-compatible endpoint: OpenRouter (free models), Ollama, vLLM, Groq, ...

Standard library only (urllib), so the agent adds no dependency. The API key is never logged or written
to transcripts. Retries transient failures (429, 5xx, network) with exponential backoff, and prices each
call so the budget guard can stop a run before it spends more than allowed (free models cost 0).
"""
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

OPENROUTER = "https://openrouter.ai/api/v1"
RETRY_STATUS = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """The endpoint failed or returned something unusable after all retries."""


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    usd: float
    model: str  # the model the endpoint says served the request


@dataclass
class ChatClient:
    base_url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    temperature: float = 0.2  # fixed per model and logged with every run (§18.2 rule 6)
    max_tokens: int = 4096
    seed: int | None = None
    reasoning_tokens: int | None = None  # cap on hidden reasoning (OpenRouter reasoning.max_tokens)
    timeout: float = 300.0
    retries: int = 6  # with 429 backoff this waits up to ~6.5 min for a free upstream to recover
    usd_per_m_in: float = 0.0
    usd_per_m_out: float = 0.0
    sleep: Callable[[float], None] = field(default=time.sleep, repr=False)

    def settings(self) -> dict[str, Any]:
        """Everything needed to reproduce the sampling, without the key."""
        return {"base_url": self.base_url, "model": self.model, "temperature": self.temperature,
                "max_tokens": self.max_tokens, "seed": self.seed, "reasoning_tokens": self.reasoning_tokens}

    def complete(self, messages: list[dict[str, str]]) -> Completion:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.temperature,
                                "max_tokens": self.max_tokens}
        if self.seed is not None:
            body["seed"] = self.seed
        if self.reasoning_tokens is not None:
            body["reasoning"] = {"max_tokens": self.reasoning_tokens}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base_url.rstrip("/") + "/chat/completions",
                                     data=json.dumps(body).encode(), headers=headers, method="POST")
        last, wait = "no attempt made", 0.0
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return self._parse(json.loads(resp.read().decode()))
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                last = f"HTTP {e.code}: {detail}"
                if e.code not in RETRY_STATUS:
                    raise LLMError(last) from None
                # free-tier upstreams rate-limit per minute: honor Retry-After, else wait longer than for 5xx
                after = e.headers.get("Retry-After") if e.headers else None
                wait = float(after) if after and after.isdigit() else (min(15.0 * 2.0 ** attempt, 120.0)
                                                                         if e.code == 429 else 0.0)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = f"network error: {e}"
            except (json.JSONDecodeError, KeyError, IndexError, TypeError) as e:
                raise LLMError(f"malformed response: {type(e).__name__}: {e}") from None
            if attempt < self.retries:
                self.sleep(wait or min(2.0 ** attempt, 30.0))
                wait = 0.0
        raise LLMError(f"gave up after {self.retries + 1} attempts: {last}")

    def _parse(self, d: dict[str, Any]) -> Completion:
        if "error" in d:  # some gateways return 200 with an error object
            raise LLMError(f"endpoint error: {str(d['error'])[:300]}")
        text = d["choices"][0]["message"].get("content") or ""
        usage = d.get("usage") or {}
        p, c = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
        usd = p * self.usd_per_m_in / 1e6 + c * self.usd_per_m_out / 1e6
        return Completion(text, p, c, usd, d.get("model", self.model))
