"""Unified OpenAI-compatible LLM client with provider routing, connection pooling, and retries."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import httpx

from config import (
    DEFAULT_LLAMA_MODEL,
    DEFAULT_LLAMA_URL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    load_credentials,
)

_REFUSAL_RE = re.compile(
    r"(?:^|\n)\s*(?:"
    r"i(?:'m| am)\s+sorry,?\s+(?:but\s+)?i\s+(?:can(?:'t|not)|am\s+unable\s+to)"
    r"|i\s+(?:cannot|can't|won't|will\s+not)\s+(?:fulfill|comply|assist|generate|write|create|process)\b"
    r"|as\s+an\s+ai(?:\s+language\s+model)?,?\s+i\s+(?:cannot|can't)"
    r"|this\s+request\s+(?:violates|goes\s+against)"
    r")",
    re.IGNORECASE,
)

_MAX_TOK_CACHE_SIZE = 2048


def is_refusal_response(text: str) -> bool:
    """Detect explicit policy refusal boilerplate so callers can route cleanly to an uncensored model."""
    stripped = (text or "").strip()
    if not stripped:
        return False
    # Only flag short/boilerplate refusals or explicit opening apologies
    return len(stripped) < 1200 and bool(_REFUSAL_RE.search(stripped[:400]))


class LLMClient:
    """Routes requests across Groq, NVIDIA NIM (round-robin), OpenRouter, or local Ollama/llama-server."""

    def __init__(
        self,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        llama_url: str = DEFAULT_LLAMA_URL,
    ) -> None:
        creds = load_credentials(allow_missing=True)
        self.groq_key: str | None = creds["groq_key"]  # type: ignore[assignment]
        self.nvidia_keys: list[str] = list(creds["nvidia_keys"])  # type: ignore[list-item]
        self.openrouter_key: str | None = creds["openrouter_key"]  # type: ignore[assignment]
        self._dead_nvidia_keys: set[str] = set()
        self._nv_idx: int = 0
        self.ollama_url = ollama_url.rstrip("/")
        self.llama_url = llama_url.rstrip("/")
        self.last_finish_reason: str = ""
        self._tok_cache: dict[str, list[int]] = {}
        self._http_client: httpx.Client | None = None

    def _get_http_client(self) -> httpx.Client:
        """Lazily create a persistent HTTP client with connection pooling for keep-alive reuse."""
        if self._http_client is None or self._http_client.is_closed:
            limits = httpx.Limits(max_connections=20, max_keepalive_connections=10)
            self._http_client = httpx.Client(limits=limits)
        return self._http_client

    def close(self) -> None:
        """Close the pooled HTTP client cleanly."""
        if self._http_client is not None and not self._http_client.is_closed:
            self._http_client.close()
            self._http_client = None

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _next_nvidia_key(self) -> str:
        active = [k for k in self.nvidia_keys if k not in self._dead_nvidia_keys]
        if not active:
            raise RuntimeError("No valid NVIDIA NIM keys remaining in CREDENTIALS.md")
        key = active[self._nv_idx % len(active)]
        self._nv_idx += 1
        return key

    def _endpoint(self, provider: str) -> tuple[str, dict[str, str], str]:
        if provider == "groq":
            if not self.groq_key:
                raise RuntimeError("Groq key missing in CREDENTIALS.md")
            return (
                "https://api.groq.com/openai/v1/chat/completions",
                {"Authorization": f"Bearer {self.groq_key}"},
                "openai/gpt-oss-20b",
            )
        if provider == "groq_code":
            if not self.groq_key:
                raise RuntimeError("Groq key missing in CREDENTIALS.md")
            return (
                "https://api.groq.com/openai/v1/chat/completions",
                {"Authorization": f"Bearer {self.groq_key}"},
                "qwen/qwen3.8-27b",
            )
        if provider == "nvidia":
            if not self.nvidia_keys:
                raise RuntimeError("NVIDIA NIM keys missing in CREDENTIALS.md")
            key = self._next_nvidia_key()
            return (
                "https://integrate.api.nvidia.com/v1/chat/completions",
                {"Authorization": f"Bearer {key}"},
                "nvidia/nemotron-3.5-lightning-30b-a3b",
            )
        if provider == "openrouter":
            if not self.openrouter_key:
                raise RuntimeError("OpenRouter key missing in CREDENTIALS.md")
            return (
                "https://openrouter.ai/api/v1/chat/completions",
                {
                    "Authorization": f"Bearer {self.openrouter_key}",
                    "HTTP-Referer": "https://theeducode.com",
                    "X-Title": "EduCode Novel Engine",
                },
                "openrouter/free",
            )
        if provider == "ollama":
            return (
                f"{self.ollama_url}/chat/completions",
                {"Authorization": "Bearer ollama"},
                DEFAULT_OLLAMA_MODEL,
            )
        if provider == "llama":
            return (
                f"{self.llama_url}/chat/completions",
                {"Authorization": "Bearer llama"},
                DEFAULT_LLAMA_MODEL,
            )
        raise ValueError(f"Unknown provider: {provider}")

    def tokenize_llama(self, text: str) -> list[int]:
        """Tokenize text via llama-server /tokenize for per-request logit_bias (bounded cache)."""
        if not text:
            return []
        if text in self._tok_cache:
            return self._tok_cache[text]
        base = self.llama_url[:-3] if self.llama_url.endswith("/v1") else self.llama_url.rstrip("/")
        try:
            client = self._get_http_client()
            r = client.post(f"{base}/tokenize", json={"content": text}, timeout=5.0)
            if r.status_code == 200:
                toks = [int(t) for t in r.json().get("tokens", []) if isinstance(t, int)]
                if len(self._tok_cache) >= _MAX_TOK_CACHE_SIZE:
                    self._tok_cache.pop(next(iter(self._tok_cache)))
                self._tok_cache[text] = toks
                return toks
        except Exception:
            # Do not permanently cache transient failures as []
            return []
        return []

    def _chat_once(
        self,
        messages: list[dict[str, str]],
        provider: str,
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        json_mode: bool = False,
        retries: int = 3,
        enable_thinking: bool = True,
        extra_params: dict[str, Any] | None = None,
    ) -> str:
        """Execute a chat completion against a single provider with retries."""
        self.last_finish_reason = ""
        last_err: Exception | None = None
        timeout_sec = 300.0 if provider in ("ollama", "llama") else 120.0
        req_timeout = httpx.Timeout(timeout_sec, connect=10.0)
        max_attempts = max(retries, len(self.nvidia_keys) + 2) if provider == "nvidia" else retries
        client = self._get_http_client()
        for attempt in range(max_attempts):
            url, headers, default_model = self._endpoint(provider)
            payload: dict[str, Any] = {
                "model": model or default_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            if provider in ("nvidia", "llama") and not enable_thinking:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            if provider == "ollama" and (not enable_thinking or json_mode):
                payload["reasoning_effort"] = "none"
            if extra_params and provider == "llama":
                for k, v in extra_params.items():
                    if k not in ("model", "messages", "max_tokens", "chat_template_kwargs"):
                        payload[k] = v
            try:
                resp = client.post(url, headers=headers, json=payload, timeout=req_timeout)
                if resp.status_code == 429:
                    last_err = RuntimeError(f"HTTP 429 rate limited by {provider}")
                    time.sleep(2.0 * (attempt + 1))
                    continue
                if provider == "nvidia" and resp.status_code in (401, 403):
                    # Retire dead/revoked key and rotate immediately to next active NVIDIA key
                    bad_key = headers["Authorization"].replace("Bearer ", "")
                    self._dead_nvidia_keys.add(bad_key)
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                    continue
                if resp.status_code in (400, 403, 451):
                    # Content moderation / bad request won't recover on retries against the same host
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                resp.raise_for_status()
                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    raise RuntimeError(f"No choices returned from {provider}")
                msg = choices[0].get("message") or {}
                content = (msg.get("content") or "").strip()
                if not content and provider in ("ollama", "llama", "nvidia") and enable_thinking:
                    # Thinking tokens consumed budget before visible output; disable thinking and retry
                    last_err = RuntimeError(f"Empty content while thinking enabled on {provider}")
                    enable_thinking = False
                    continue
                if not content:
                    raise RuntimeError(f"Empty content from {provider}")
                if provider not in ("ollama", "llama") and is_refusal_response(content):
                    raise RuntimeError(f"Content refusal from {provider}: {content[:160]}")
                # expose truncation signal: 'length' means the budget cut the text mid-sentence
                self.last_finish_reason = str(choices[0].get("finish_reason") or "")
                return content
            except Exception as exc:
                last_err = exc
                if "No valid NVIDIA NIM keys" in str(exc):
                    break
                if provider not in ("ollama", "llama") and (
                    "Content refusal" in str(exc)
                    or "HTTP 400" in str(exc)
                    or "HTTP 403" in str(exc)
                    or "HTTP 451" in str(exc)
                ):
                    break
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM call failed ({provider}) after {max_attempts} attempts: {last_err}")

    def _fallback_chain(self, primary: str, fallback_provider: str | None) -> list[str]:
        """Build ordered fallback providers, preferring cloud planners before 4B llama."""
        if not fallback_provider or fallback_provider == primary:
            return []
        chain: list[str] = []
        if primary == "nvidia" and fallback_provider == "llama":
            if self.groq_key:
                chain.append("groq")
            if self.openrouter_key:
                chain.append("openrouter")
        if fallback_provider not in chain:
            chain.append(fallback_provider)
        return chain

    def chat(
        self,
        messages: list[dict[str, str]],
        provider: str = "nvidia",
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        json_mode: bool = False,
        retries: int = 3,
        fallback_provider: str | None = "llama",
        enable_thinking: bool = True,
        extra_params: dict[str, Any] | None = None,
    ) -> str:
        """Send a chat request, falling back through cloud providers then an uncensored provider."""
        try:
            return self._chat_once(
                messages=messages,
                provider=provider,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
                retries=retries,
                enable_thinking=enable_thinking,
                extra_params=extra_params,
            )
        except Exception as primary_err:
            last_err: Exception = primary_err
            for fb in self._fallback_chain(provider, fallback_provider):
                print(f"      [Fallback] {provider} -> {fb} ({str(last_err)[:100]})")
                try:
                    return self._chat_once(
                        messages=messages,
                        provider=fb,
                        model=None,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        json_mode=False,
                        retries=2,
                        enable_thinking=enable_thinking,
                        extra_params=extra_params,
                    )
                except Exception as fb_err:
                    last_err = RuntimeError(f"{primary_err} | Fallback ({fb}) failed: {fb_err}")
            if last_err is not primary_err:
                raise last_err from primary_err
            raise

    def chat_json(
        self,
        messages: list[dict[str, str]],
        provider: str = "nvidia",
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 3000,
        fallback_provider: str | None = "llama",
    ) -> dict[str, Any]:
        """Request JSON output and parse defensively, retrying/falling back on malformed JSON."""
        last_err: Exception | None = None
        candidates = [provider] + self._fallback_chain(provider, fallback_provider)
        for idx_p, attempt_prov in enumerate(candidates):
            tries = 2 if attempt_prov == provider else 1
            for t in range(tries):
                try:
                    eff_tokens = max(max_tokens, 6000) if attempt_prov == "nvidia" else max_tokens
                    raw = self.chat(
                        messages=messages,
                        provider=attempt_prov,
                        model=model if attempt_prov == provider else None,
                        temperature=temperature,
                        max_tokens=eff_tokens,
                        json_mode=(attempt_prov in ("groq", "groq_code", "nvidia")),
                        fallback_provider=None,
                        enable_thinking=False,
                    ).strip()
                    if raw.startswith("```"):
                        raw = raw.split("\n", 1)[-1]
                        if raw.endswith("```"):
                            raw = raw.rsplit("```", 1)[0]
                    start = raw.find("{")
                    end = raw.rfind("}")
                    if start != -1 and end > start:
                        raw = raw[start : end + 1]
                    raw_clean = re.sub(r",\s*([}\]])", r"\1", raw)
                    try:
                        parsed = json.loads(raw_clean, strict=False)
                    except json.JSONDecodeError:
                        # Recover when trailing prose after the JSON object contains a stray "}"
                        parsed, _ = json.JSONDecoder(strict=False).raw_decode(raw_clean)
                    if not isinstance(parsed, dict):
                        raise json.JSONDecodeError("Expected JSON object", raw_clean, 0)
                    return parsed
                except Exception as exc:
                    last_err = exc
                    if isinstance(exc, json.JSONDecodeError) and t == 0 and tries > 1:
                        continue
                    break
            if idx_p + 1 < len(candidates):
                print(f"      [JSON Fallback] {attempt_prov} -> {candidates[idx_p + 1]} ({str(last_err)[:90]})")
        raise RuntimeError(f"chat_json failed ({provider}): {last_err}")
