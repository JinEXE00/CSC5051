"""OpenAI-compatible asynchronous client with stage cache, budget, and JSONL logs."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from src.budget import BudgetManager
from src.cache import StageCache, cache_key, content_hash


class LLMRequestError(RuntimeError):
    pass


def _load_project_env() -> None:
    """Load simple KEY=value entries without overriding the parent environment."""
    path = Path(__file__).resolve().parents[1] / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, value = stripped.partition("=")
        key = key.strip()
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].rstrip()
        os.environ.setdefault(key, value)


class LLMClient:
    def __init__(self, *, base_url: str, model: str, api_key_env: str,
                 model_version: str | None = None,
                 cache: StageCache, budget: BudgetManager, results_dir: str | Path,
                 max_concurrency: int, timeout_seconds: float,
                 max_retries: int, max_input_tokens: int, max_output_tokens: int,
                 system_prompt: str = "", retry_backoff_seconds: float = 0.5,
                 extra_body: dict[str, Any] | None = None,
                 input_price_per_million: float | None = None,
                 output_price_per_million: float | None = None,
                 default_temperature: float | None = None,
                 default_top_p: float | None = None):
        _load_project_env()
        if not base_url or not model:
            raise ValueError("base_url and model must be configured")
        if max_concurrency < 1 or max_retries < 0:
            raise ValueError("Invalid concurrency or retry setting")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.model_version = model_version
        self.api_key_env = api_key_env
        self.cache = cache
        self.budget = budget
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout_seconds
        self.max_retries = max_retries
        self.max_concurrency = max_concurrency
        self.max_input_tokens = max_input_tokens
        self.max_output_tokens = max_output_tokens
        self.system_prompt = system_prompt
        self.retry_backoff = retry_backoff_seconds
        self.extra_body = dict(extra_body or {})
        self.input_price = input_price_per_million
        self.output_price = output_price_per_million
        self.default_temperature = default_temperature
        self.default_top_p = default_top_p
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._key_locks: dict[str, asyncio.Lock] = {}
        self._log_lock = asyncio.Lock()

    async def complete(self, *, stage: str, identity: dict[str, Any],
                       user_prompt: str, problem_id: str,
                       candidate_id: str | None = None,
                       candidate_pool_id: str | None = None,
                       run_id: int | str | None = None,
                       seed: int | None = None, sample_idx: int | None = None,
                       temperature: float | None = None, top_p: float | None = None,
                       max_output_tokens: int | None = None,
                       system_prompt: str | None = None,
                       extra_body: dict[str, Any] | None = None) -> dict[str, Any]:
        effective_system_prompt = self.system_prompt if system_prompt is None else system_prompt
        effective_extra_body = self.extra_body if extra_body is None else dict(extra_body)
        if temperature is None:
            temperature = self.default_temperature
        if top_p is None:
            top_p = self.default_top_p
        output_limit = max_output_tokens or self.max_output_tokens
        if output_limit > self.max_output_tokens:
            raise ValueError("Per-request output limit exceeds configured maximum")
        if stage == "generation":
            expected = {
                "model": self.model,
                "model_version": self.model_version,
                "system_prompt_hash": content_hash(effective_system_prompt),
                "input_hash": content_hash(user_prompt),
                "temperature": temperature,
                "top_p": top_p,
                "max_output_tokens": output_limit,
                "sample_idx": sample_idx,
                "seed": seed,
                "extra_body": effective_extra_body,
            }
            for field, value in expected.items():
                if identity.get(field) != value:
                    raise ValueError(f"Generation cache identity does not match request field {field}")
        elif stage == "verification":
            if identity.get("verifier_model") != self.model:
                raise ValueError("Verification cache identity model does not match client")
            if identity.get("verifier_version") != self.model_version:
                raise ValueError("Verification cache identity version does not match client")
            if identity.get("verifier_prompt_hash") != content_hash(user_prompt):
                raise ValueError("Verification cache identity prompt does not match request")
            if identity.get("system_prompt_hash") != content_hash(effective_system_prompt):
                raise ValueError("Verification cache identity system prompt does not match request")
            if identity.get("extra_body", {}) != effective_extra_body:
                raise ValueError("Verification cache identity extra_body does not match request")
        elif stage == "reflection":
            if identity.get("reflection_model") != self.model:
                raise ValueError("Reflection cache identity model does not match client")
            if identity.get("reflection_version") != self.model_version:
                raise ValueError("Reflection cache identity version does not match client")
            if identity.get("reflection_prompt_hash") != content_hash(user_prompt):
                raise ValueError("Reflection cache identity prompt does not match request")
            if identity.get("system_prompt_hash") != content_hash(effective_system_prompt):
                raise ValueError("Reflection cache identity system prompt does not match request")
            if identity.get("extra_body", {}) != effective_extra_body:
                raise ValueError("Reflection cache identity extra_body does not match request")
        key = cache_key(stage, identity)
        lock = self._key_locks.setdefault(key, asyncio.Lock())
        async with lock:
            cached = self.cache.get(key)
            if cached is not None:
                return {**cached, "cached": True, "cache_key": key,
                        "request_latency_seconds": 0.0,
                        "cache_lookup_latency_seconds": 0.0,
                        "cost_incurred_usd": 0.0}

            # UTF-8 byte count is a conservative token upper bound. Refuse prompts
            # larger than the configured hard request bound before calling the API.
            input_token_bound = len((effective_system_prompt + user_prompt).encode("utf-8"))
            if input_token_bound > self.max_input_tokens:
                raise ValueError("Prompt exceeds the configured input-token safety bound")
            reservation = self.budget.reserve(
                input_token_bound, output_limit,
                input_price_per_million=self.input_price,
                output_price_per_million=self.output_price,
            )
            request_id = uuid.uuid4().hex
            started = time.perf_counter()
            api_key = os.environ.get(self.api_key_env)
            if not api_key:
                self.budget.release(reservation)
                raise RuntimeError(f"Required environment variable {self.api_key_env} is not set")

            result: dict[str, Any] | None = None
            error_text: str | None = None
            retries = 0
            service_started: float | None = None
            try:
                async with self._semaphore:
                    service_started = time.perf_counter()
                    for attempt in range(self.max_retries + 1):
                        retries = attempt
                        try:
                            result = await asyncio.to_thread(
                                self._post, api_key, user_prompt, effective_system_prompt, temperature,
                                top_p, output_limit, effective_extra_body, seed
                            )
                            break
                        except Exception as exc:  # bounded retries; details are logged below
                            error_text = str(exc)
                            if isinstance(exc, urllib.error.HTTPError):
                                retryable = exc.code == 429 or exc.code in (500, 502, 503, 504)
                            elif isinstance(exc, LLMRequestError):
                                retryable = "HTTP 429" in str(exc) or any(
                                    f"HTTP {status}" in str(exc) for status in (500, 502, 503, 504)
                                )
                            else:
                                retryable = isinstance(exc, (urllib.error.URLError, TimeoutError))
                            if not retryable or attempt >= self.max_retries:
                                raise
                            if self.retry_backoff:
                                await asyncio.sleep(self.retry_backoff * (2 ** attempt))
                assert result is not None
                latency = time.perf_counter() - started
                service_latency = time.perf_counter() - service_started
                usage = result["usage"]
                usage_estimated = usage is None
                if usage is None:
                    usage = {
                        "input_tokens": max(1, math.ceil(len((effective_system_prompt + user_prompt).encode("utf-8")) / 4)),
                        "output_tokens": max(1, math.ceil(len(result["text"].encode("utf-8")) / 4)),
                    }
                if usage["input_tokens"] > input_token_bound or usage["output_tokens"] > output_limit:
                    raise LLMRequestError("Provider usage exceeded the pre-request token reservation bounds")
                cost = self.budget.settle(
                    reservation, usage["input_tokens"], usage["output_tokens"],
                    input_price_per_million=self.input_price,
                    output_price_per_million=self.output_price,
                )
                response_record = {
                    "request_id": request_id,
                    "text": result["text"],
                    "usage": usage,
                    "usage_estimated": usage_estimated,
                    "latency_seconds": latency,
                    "service_latency_seconds": service_latency,
                    "estimated_cost_usd": cost,
                    "cost_incurred_usd": cost,
                    "request_latency_seconds": latency,
                    "cached": False,
                }
                request_record = {
                    "request_id": request_id,
                    "problem_id": problem_id,
                    "candidate_id": candidate_id,
                    "candidate_pool_id": candidate_pool_id,
                    "stage": stage,
                    "model": self.model,
                    "run_id": run_id,
                    "seed": seed,
                    "sample_idx": sample_idx,
                    "prompt_hash": identity.get("generation_prompt_hash") or identity.get(
                        "verifier_prompt_hash") or identity.get("reflection_prompt_hash"),
                    "request_hash": key,
                    "input_tokens": usage["input_tokens"],
                    "output_tokens": usage["output_tokens"],
                    "latency_seconds": latency,
                    "service_latency_seconds": service_latency,
                    "estimated_cost_usd": cost,
                    "status": "ok",
                    "error": None,
                    "cached": False,
                    "retry_count": retries,
                    "usage_estimated": usage_estimated,
                    "temperature": temperature,
                    "top_p": top_p,
                    "max_output_tokens": output_limit,
                }
                await self._append("requests.jsonl", request_record)
                await self._append("responses.jsonl", {
                    "request_id": request_id,
                    "raw_response": result["text"],
                })
                self.cache.put(key, response_record)
                return {**response_record, "cache_key": key}
            except Exception as exc:
                self.budget.release(reservation)
                await self._append("requests.jsonl", {
                    "request_id": request_id,
                    "problem_id": problem_id,
                    "candidate_id": candidate_id,
                    "candidate_pool_id": candidate_pool_id,
                    "stage": stage,
                    "model": self.model,
                    "run_id": run_id,
                    "seed": seed,
                    "sample_idx": sample_idx,
                    "request_hash": key,
                    "latency_seconds": time.perf_counter() - started,
                    "service_latency_seconds": (
                        None if service_started is None
                        else time.perf_counter() - service_started
                    ),
                    "estimated_cost_usd": 0.0,
                    "status": "error",
                    "error": error_text or str(exc),
                    "cached": False,
                    "retry_count": retries,
                })
                raise

    def _post(self, api_key: str, user_prompt: str, system_prompt: str,
              temperature: float | None, top_p: float | None, max_output_tokens: int,
              extra_body: dict[str, Any], seed: int | None = None) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_output_tokens,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p
        if seed is not None:
            payload["seed"] = seed
        reserved_fields = {"model", "messages", "max_tokens"}
        conflicting = reserved_fields.intersection(extra_body)
        if conflicting:
            raise ValueError(f"extra_body cannot override reserved fields: {sorted(conflicting)}")
        payload.update(extra_body)
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}",
                     "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise LLMRequestError(f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}") from exc
        text = body["choices"][0]["message"]["content"]
        usage_raw = body.get("usage")
        usage = None if not usage_raw else {
            "input_tokens": int(usage_raw.get("prompt_tokens", 0)),
            "output_tokens": int(usage_raw.get("completion_tokens", 0)),
        }
        return {"text": text or "", "usage": usage}

    async def _append(self, filename: str, row: dict[str, Any]) -> None:
        async with self._log_lock:
            path = self.results_dir / filename
            with path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
