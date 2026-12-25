"""Persistent content-addressed cache for generation, verification, and reflection."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any


def content_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def cache_key(stage: str, identity: dict[str, Any]) -> str:
    if stage not in {"generation", "verification", "reflection"}:
        raise ValueError(f"Unsupported cache stage: {stage}")
    key_identity = dict(identity)
    if stage == "generation":
        # Method and total candidate count describe experiment use, not request identity.
        key_identity.pop("method", None)
        key_identity.pop("N", None)
    canonical = json.dumps({"stage": stage, **key_identity}, sort_keys=True,
                           separators=(",", ":"), ensure_ascii=False)
    return content_hash(canonical)


def generation_identity(*, problem_id: str, model: str, model_version: str | None,
                        generation_prompt: str, user_input: str,
                        system_prompt: str, temperature: float,
                        top_p: float, max_output_tokens: int, seed: int | None,
                        sample_idx: int,
                        extra_body: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "problem_id": problem_id,
        "model": model,
        "model_version": model_version,
        "generation_prompt_hash": content_hash(generation_prompt),
        "system_prompt_hash": content_hash(system_prompt),
        "temperature": temperature,
        "top_p": top_p,
        "max_output_tokens": max_output_tokens,
        "seed": seed,
        "sample_idx": sample_idx,
        "input_hash": content_hash(user_input),
        "extra_body": extra_body or {},
    }


def verification_identity(*, candidate: str, model: str, model_version: str | None,
                          prompt: str, parameters: dict[str, Any],
                          system_prompt: str = "",
                          extra_body: dict[str, Any] | None = None) -> dict[str, Any]:
    """A pointwise key: one candidate content hash per verification request."""
    return {
        "candidate_hash": content_hash(candidate),
        "verifier_model": model,
        "verifier_version": model_version,
        "verifier_prompt_hash": content_hash(prompt),
        "system_prompt_hash": content_hash(system_prompt),
        "extra_body": extra_body or {},
        "verifier_parameters": parameters,
    }


def reflection_identity(*, initial_response: str, model: str,
                        model_version: str | None, prompt: str,
                        parameters: dict[str, Any],
                        system_prompt: str = "",
                        extra_body: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "initial_response_hash": content_hash(initial_response),
        "reflection_model": model,
        "reflection_version": model_version,
        "reflection_prompt_hash": content_hash(prompt),
        "system_prompt_hash": content_hash(system_prompt),
        "extra_body": extra_body or {},
        "reflection_parameters": parameters,
    }


class StageCache:
    """One atomic JSON file per key; safe for concurrent readers and writers."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def get(self, key: str) -> dict[str, Any] | None:
        path = self.directory / f"{key}.json"
        with self._lock:
            try:
                with path.open(encoding="utf-8") as stream:
                    return json.load(stream)
            except FileNotFoundError:
                return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        path = self.directory / f"{key}.json"
        with self._lock:
            fd, temporary = tempfile.mkstemp(prefix=f".{key}.", suffix=".tmp",
                                             dir=self.directory)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                    json.dump(value, stream, ensure_ascii=False, sort_keys=True)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
