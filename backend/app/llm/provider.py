from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional

from app.config import Settings, settings

MODEL_PRICING_PER_1K: Dict[str, tuple[float, float]] = {
    "gpt-4o": (0.0025, 0.0100),
    "gpt-4o-mini": (0.00015, 0.00060),
    "claude-3-5-sonnet": (0.0030, 0.0150),
    "local-analytical": (0.0, 0.0),
}


@dataclass(frozen=True)
class LLMCallResult:
    content: str
    model: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    estimated_cost_usd: float
    used_remote_llm: bool = False


class CircuitBreaker:
    """Failure-threshold circuit breaker protecting external LLM calls."""

    def __init__(self, failure_threshold: int = 3, recovery_timeout_s: float = 45.0) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self.failures = 0
        self.opened_at: Optional[float] = None

    def allow_request(self) -> bool:
        if self.opened_at is None:
            return True
        if (time.monotonic() - self.opened_at) >= self.recovery_timeout_s:
            self.opened_at = None
            self.failures = 0
            return True
        return False

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.opened_at = time.monotonic()


def estimate_cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_1K.get(model, (0.0005, 0.0015))
    return round((tokens_in / 1000.0) * in_rate + (tokens_out / 1000.0) * out_rate, 6)


class LLMGateway:
    """
    Unified LLM gateway supporting OpenAI/vLLM-compatible chat completions with
    exponential backoff retry, circuit breaking, and deterministic local fallback.
    """

    def __init__(self, cfg: Settings = settings) -> None:
        self.cfg = cfg
        self.breaker = CircuitBreaker()

    @property
    def has_remote_credentials(self) -> bool:
        return bool(self.cfg.openai_api_key) and self.cfg.llm_provider != "local"

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
        fallback_payload: Optional[Dict[str, Any]] = None,
    ) -> tuple[Dict[str, Any], LLMCallResult]:
        target_model = model or self.cfg.generator_model
        est_in = max(16, int((len(system_prompt.split()) + len(user_prompt.split())) * 1.3))

        if not self.has_remote_credentials or not self.breaker.allow_request():
            payload = fallback_payload or {}
            text = json.dumps(payload)
            est_out = max(12, int(len(text.split()) * 1.3))
            return payload, LLMCallResult(
                content=text,
                model="local-analytical",
                tokens_in=est_in,
                tokens_out=est_out,
                latency_ms=0.1,
                estimated_cost_usd=estimate_cost_usd(target_model, est_in, est_out),
                used_remote_llm=False,
            )

        body = {
            "model": target_model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        encoded = json.dumps(body).encode("utf-8")

        t0 = time.perf_counter()
        for attempt in range(self.cfg.llm_max_retries + 1):
            req = urllib.request.Request(
                f"{self.cfg.openai_base_url.rstrip('/')}/chat/completions",
                data=encoded,
                headers={
                    "Authorization": f"Bearer {self.cfg.openai_api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.cfg.llm_timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                content = raw["choices"][0]["message"]["content"]
                usage = raw.get("usage", {})
                tok_in = int(usage.get("prompt_tokens", est_in))
                tok_out = int(usage.get("completion_tokens", max(16, len(content.split()))))
                parsed = json.loads(content)
                self.breaker.record_success()
                return parsed, LLMCallResult(
                    content=content,
                    model=target_model,
                    tokens_in=tok_in,
                    tokens_out=tok_out,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    estimated_cost_usd=estimate_cost_usd(target_model, tok_in, tok_out),
                    used_remote_llm=True,
                )
            except Exception:
                self.breaker.record_failure()
                if attempt < self.cfg.llm_max_retries:
                    time.sleep(0.25 * (2**attempt))

        payload = fallback_payload or {}
        text = json.dumps(payload)
        est_out = max(12, int(len(text.split()) * 1.3))
        return payload, LLMCallResult(
            content=text,
            model="local-analytical",
            tokens_in=est_in,
            tokens_out=est_out,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            estimated_cost_usd=estimate_cost_usd(target_model, est_in, est_out),
            used_remote_llm=False,
        )
