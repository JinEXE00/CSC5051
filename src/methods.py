"""M0-M6 orchestration with nested candidate reuse and pointwise verifiers."""

from __future__ import annotations

import asyncio
import json
import math
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from src.cache import (
    cache_key,
    content_hash,
    generation_identity,
    reflection_identity,
    verification_identity,
)
from src.grader import equivalent_answers, extract_final_answer, grade_response, parse_math_answer
from src.llm_client import LLMClient
from src.prompts import (
    GENERATION_PROMPT,
    GENERATION_VERSION,
    REFLECTION_PROMPT,
    REFLECTION_VERSION,
    STRONG_VERIFIER_PROMPT,
    STRONG_VERIFIER_VERSION,
    SYSTEM_PROMPT,
    WEAK_VERIFIER_PROMPT,
    WEAK_VERIFIER_VERSION,
)


METHOD_CANDIDATES = {"M0": 1, "M1": 4, "M2": 8, "M3": 4, "M4": 4, "M5": 1, "M6": 7}


def _parallel_generation_wall_time(candidates: list[dict[str, Any]],
                                  max_concurrency: int) -> float:
    """Reconstruct candidate-pool wall time from per-request service durations.

    Candidates are scheduled in sample_idx order. Each max_concurrency-sized
    wave runs in parallel, so pool latency is the sum of the slowest request in
    each wave. Cached candidates retain the original service duration.
    """
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")
    ordered = sorted(candidates, key=lambda item: item["sample_idx"])
    durations = [_recorded_service_latency(item)
                 for item in ordered]
    return sum(max(durations[start:start + max_concurrency])
               for start in range(0, len(durations), max_concurrency))


def _recorded_service_latency(result: dict[str, Any]) -> float:
    """Read persisted service time, falling back for older cache entries."""
    latency = result.get("service_latency_seconds")
    if latency is None:
        latency = result.get("latency_seconds")
    if latency is None:
        latency = result.get("request_latency_seconds", 0.0)
    return float(latency)


def _pool_id(problem_id: str, run_id: int | str, seed: int | None,
             identity: dict[str, Any]) -> str:
    pool_fields = {key: value for key, value in identity.items()
                   if key != "sample_idx"}
    pool_fields.update({"problem_id": problem_id, "run_id": run_id, "seed": seed})
    return "pool-" + content_hash(json.dumps(pool_fields, sort_keys=True,
                                              separators=(",", ":")))[:20]


class PoolLatencyRegistry:
    """Persist observed generation wall times by shared pool and prefix size."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def get(self, pool_id: str, size: int) -> float | None:
        with self._lock:
            data = self._read()
            value = data.get(pool_id, {}).get(str(size))
            return float(value) if value is not None else None

    def set(self, pool_id: str, size: int, seconds: float) -> None:
        with self._lock:
            data = self._read()
            data.setdefault(pool_id, {})[str(size)] = seconds
            fd, temporary = tempfile.mkstemp(prefix=f".{self.path.name}.",
                                             suffix=".tmp", dir=self.path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                    json.dump(data, stream, indent=2)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, self.path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)

    def _read(self) -> dict[str, Any]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}


class MethodRunner:
    def __init__(self, clients: dict[str, LLMClient], results_dir: str | Path):
        self.clients = clients
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.pool_latencies = PoolLatencyRegistry(self.results_dir / "candidate_pools.json")
        self._experiment_lock = threading.Lock()

    async def run(self, method: str, problem: dict[str, Any], *, run_id: int | str,
                  seed: int | None, generation_options: dict[str, Any]) -> dict[str, Any]:
        if method not in METHOD_CANDIDATES:
            raise ValueError(f"Unsupported method: {method}")
        generator = self.clients["generator"]
        options = dict(generation_options)
        if method == "M0":
            options["temperature"] = 0.0
        for required in ("temperature", "top_p", "max_output_tokens"):
            if options.get(required) is None:
                raise ValueError(f"generation_options.{required} must be fixed before running {method}")
        count = METHOD_CANDIDATES[method]
        question = problem["question"]
        user_prompt = GENERATION_PROMPT.format(question=question)
        system_prompt = SYSTEM_PROMPT
        generator_extra = dict(generator.extra_body)
        base_identity = generation_identity(
            problem_id=problem["problem_id"], model=generator.model,
            model_version=generator.model_version,
            generation_prompt=GENERATION_PROMPT, user_input=user_prompt,
            system_prompt=system_prompt, temperature=options["temperature"],
            top_p=options["top_p"], max_output_tokens=options["max_output_tokens"],
            seed=seed, sample_idx=0, extra_body=generator_extra,
        )
        pool_id = _pool_id(problem["problem_id"], run_id, seed, base_identity)
        if method == "M6":
            missing = []
            for index in range(7):
                candidate_seed = None if seed is None else seed + index
                identity = generation_identity(
                    problem_id=problem["problem_id"], model=generator.model,
                    model_version=generator.model_version,
                    generation_prompt=GENERATION_PROMPT, user_input=user_prompt,
                    system_prompt=system_prompt, temperature=options["temperature"],
                    top_p=options["top_p"], max_output_tokens=options["max_output_tokens"],
                    seed=candidate_seed, sample_idx=index, extra_body=generator_extra,
                )
                if generator.cache.get(cache_key("generation", identity)) is None:
                    missing.append(index)
            if missing:
                raise RuntimeError(
                    "M6 requires M2's cached sample_idx 0..6; missing indices: " +
                    ", ".join(map(str, missing)) + ". No API request was sent."
                )
        async def generate(index: int) -> dict[str, Any]:
            candidate_seed = None if seed is None else seed + index
            identity = generation_identity(
                problem_id=problem["problem_id"], model=generator.model,
                model_version=generator.model_version,
                generation_prompt=GENERATION_PROMPT, user_input=user_prompt,
                system_prompt=system_prompt, temperature=options["temperature"],
                top_p=options["top_p"], max_output_tokens=options["max_output_tokens"],
                seed=candidate_seed, sample_idx=index, extra_body=generator_extra,
            )
            candidate_id = f"{pool_id}-candidate-{index:02d}"
            result = await generator.complete(
                stage="generation", identity=identity, user_prompt=user_prompt,
                system_prompt=system_prompt, extra_body=generator_extra,
                problem_id=problem["problem_id"], candidate_id=candidate_id,
                candidate_pool_id=pool_id, run_id=run_id, seed=candidate_seed,
                sample_idx=index, temperature=options["temperature"],
                top_p=options["top_p"], max_output_tokens=options["max_output_tokens"],
            )
            return {"candidate_id": candidate_id, "candidate_pool_id": pool_id,
                    "sample_idx": index, **result}

        early_stopped = False
        if method == "M6":
            first_three = await asyncio.gather(*(generate(index) for index in range(3)))
            first_answers = [extract_final_answer(item["text"]).extracted_answer for item in first_three]
            early_stopped = all(
                answer is not None and parse_math_answer(answer) is not None
                for answer in first_answers
            ) and all(equivalent_answers(first_answers[0], answer) is True
                      for answer in first_answers[1:])
            first_latency = _parallel_generation_wall_time(
                first_three, generator.max_concurrency
            )
            if early_stopped:
                candidates = first_three
                generation_latency = first_latency
            else:
                last_four = await asyncio.gather(*(generate(index) for index in range(3, 7)))
                candidates = first_three + last_four
                generation_latency = first_latency + _parallel_generation_wall_time(
                    last_four, generator.max_concurrency
                )
        else:
            candidates = await asyncio.gather(*(generate(index) for index in range(count)))
            generation_latency = _parallel_generation_wall_time(
                candidates, generator.max_concurrency
            )
            # Each pool size owns its own reconstructed latency. In particular,
            # N=8 must never overwrite the N=4 prefix used by M1/M3/M4.
            self.pool_latencies.set(pool_id, count, generation_latency)

        verifier_results: list[dict[str, Any]] = []
        verification_latency = 0.0
        reflection_result: dict[str, Any] | None = None
        reflection_latency = 0.0
        verifier_role: str | None = None
        selection_status = "selected"
        tie_occurred: bool | None = None
        used_candidates = candidates
        if method in {"M3", "M4"}:
            verifier_role = "weak_verifier" if method == "M3" else "strong_verifier"
            verifier_results = await self._verify(
                verifier_role, method, problem, candidates, run_id
            )
            verification_latency = _parallel_generation_wall_time(
                verifier_results, self.clients[verifier_role].max_concurrency
            )
            selected = max(verifier_results, key=lambda item: (item["score"], -item["sample_idx"]))
            chosen = candidates[selected["sample_idx"]]
        elif method in {"M0", "M5"}:
            chosen = candidates[0]
        elif method == "M6":
            if early_stopped:
                used_candidates = candidates
                chosen = candidates[0]
                selection_status = "early_stop_consensus_first_3"
                tie_occurred = False
            else:
                used_candidates = candidates
                chosen, selection_status, tie_occurred = self._majority_candidate(
                    used_candidates, discard_invalid=True, return_status=True,
                    return_tie=True,
                )
        elif method in {"M1", "M2"}:
            chosen, selection_status, tie_occurred = self._majority_candidate(
                candidates, discard_invalid=True, return_status=True, return_tie=True
            )
        else:
            chosen = self._majority_candidate(candidates)

        if method == "M5":
            reflection_role = "reflection" if "reflection" in self.clients else "generator"
            reflector = self.clients[reflection_role]
            initial_text = candidates[0]["text"]
            reflection_prompt = REFLECTION_PROMPT.format(
                question=question, initial_response=initial_text
            )
            reflection_extra = dict(reflector.extra_body)
            identity = reflection_identity(
                initial_response=initial_text, model=reflector.model,
                model_version=reflector.model_version, prompt=reflection_prompt,
                parameters={"temperature": reflector.default_temperature,
                            "top_p": reflector.default_top_p,
                            "max_output_tokens": reflector.max_output_tokens},
                system_prompt=SYSTEM_PROMPT, extra_body=reflection_extra,
            )
            reflection_result = await reflector.complete(
                stage="reflection", identity=identity, user_prompt=reflection_prompt,
                system_prompt=SYSTEM_PROMPT, extra_body=reflection_extra,
                problem_id=problem["problem_id"], candidate_id=candidates[0]["candidate_id"],
                candidate_pool_id=pool_id, run_id=run_id, sample_idx=0,
                max_output_tokens=reflector.max_output_tokens,
            )
            reflection_latency = _recorded_service_latency(reflection_result)
            final_response = reflection_result["text"]
        else:
            final_response = chosen["text"]

        grade = grade_response(final_response, problem["reference_answer"])
        if selection_status == "no_valid_votes_parse_failure":
            grade.update({
                "extraction_method": "failed",
                "extracted_answer": None,
                "parse_status": "parse_failure",
                "is_correct": False,
                "gradable": False,
                "grading_status": "ungradable",
            })
        verifier_cost = sum(item["cost_incurred_usd"] for item in verifier_results)
        reflection_cost = 0.0 if reflection_result is None else reflection_result["cost_incurred_usd"]
        shared_generation_cost = sum(candidate["estimated_cost_usd"] for candidate in used_candidates)
        generation_cost_incurred = sum(candidate["cost_incurred_usd"] for candidate in used_candidates)
        all_stage_results = used_candidates + verifier_results + ([] if reflection_result is None else [reflection_result])
        total_input = sum(item["usage"]["input_tokens"] for item in all_stage_results)
        total_output = sum(item["usage"]["output_tokens"] for item in all_stage_results)
        total_latency = generation_latency + verification_latency + reflection_latency
        record = {
            "problem_id": problem["problem_id"],
            "dataset": problem.get("dataset"),
            "method": method,
            "run_id": run_id,
            "candidate_pool_id": pool_id,
            "candidate_ids": [candidate["candidate_id"] for candidate in used_candidates],
            "candidate_pool_candidate_ids": [
                f"{pool_id}-candidate-{index:02d}" for index in range(7)
            ] if method == "M6" else [candidate["candidate_id"] for candidate in candidates],
            "candidate_request_ids": [candidate["request_id"] for candidate in used_candidates],
            "verifier_scores": verifier_results,
            "selected_candidate_id": chosen["candidate_id"],
            "initial_answer": extract_final_answer(candidates[0]["text"]).extracted_answer if method == "M5" else None,
            "reflection_response": None if reflection_result is None else reflection_result["text"],
            "revised_answer": grade["extracted_answer"] if method == "M5" else None,
            "final_answer": grade["extracted_answer"],
            "is_correct": grade["is_correct"],
            "gradable": grade["gradable"],
            "extraction_method": grade["extraction_method"],
            "parse_status": grade["parse_status"],
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "shared_generation_cost_usd": shared_generation_cost,
            "incremental_generation_cost_usd": generation_cost_incurred,
            "verification_cost_usd": verifier_cost,
            "reflection_cost_usd": reflection_cost,
            "total_cost_usd": shared_generation_cost + verifier_cost + reflection_cost,
            "cost_accounting_note": "Shared generation cost is shown per method; sum system actual cost from requests.jsonl.",
            "generation_latency_seconds": generation_latency,
            "verification_latency_seconds": verification_latency,
            "reflection_latency_seconds": reflection_latency,
            "end_to_end_latency_seconds": total_latency,
            "verifier_role": verifier_role,
            "early_stopped": early_stopped,
            "selection_status": selection_status,
            "tie_occurred": tie_occurred,
            "verifier_parse_failure_count": sum(
                bool(item["assessment"].get("parse_failure"))
                for item in verifier_results
            ),
        }
        self._append_experiment(record)
        return record

    async def _verify(self, role: str, method: str, problem: dict[str, Any],
                      candidates: list[dict[str, Any]], run_id: int | str) -> list[dict[str, Any]]:
        client = self.clients[role]
        template = WEAK_VERIFIER_PROMPT if method == "M3" else STRONG_VERIFIER_PROMPT
        async def verify(candidate: dict[str, Any]) -> dict[str, Any]:
            prompt = template.format(question=problem["question"], candidate=candidate["text"])
            extra_body = dict(client.extra_body)
            identity = verification_identity(
                candidate=candidate["text"], model=client.model,
                model_version=client.model_version, prompt=prompt,
                parameters={"temperature": client.default_temperature,
                            "top_p": client.default_top_p,
                            "max_output_tokens": client.max_output_tokens},
                system_prompt=SYSTEM_PROMPT, extra_body=extra_body,
            )
            response = await client.complete(
                stage="verification", identity=identity, user_prompt=prompt,
                system_prompt=SYSTEM_PROMPT, extra_body=extra_body,
                problem_id=problem["problem_id"], candidate_id=candidate["candidate_id"],
                candidate_pool_id=candidate.get("candidate_pool_id"), run_id=run_id,
                sample_idx=candidate["sample_idx"], max_output_tokens=client.max_output_tokens,
            )
            data = self._parse_verifier_json(response["text"], method)
            return {
                "candidate_id": candidate["candidate_id"],
                "sample_idx": candidate["sample_idx"],
                "request_id": response["request_id"],
                "score": data["score"],
                "assessment": data,
                "cached": response["cached"],
                "cost_incurred_usd": response["cost_incurred_usd"],
                "usage": response["usage"],
                "service_latency_seconds": response.get("service_latency_seconds"),
                "latency_seconds": response.get(
                    "latency_seconds", response.get("request_latency_seconds", 0.0)
                ),
            }
        # Pointwise scoring: one independent request for each candidate, concurrently.
        return await asyncio.gather(*(verify(candidate) for candidate in candidates))

    @staticmethod
    def _parse_verifier_json(response: str, method: str) -> dict[str, Any]:
        def parse_failure(reason: str) -> dict[str, Any]:
            value: dict[str, Any] = {
                "score": 0,
                "parse_failure": True,
                "parse_failure_reason": reason,
            }
            if method == "M3":
                value["brief_reason"] = "Verifier JSON parse failure"
            else:
                value.update({
                    "final_answer_correct": False,
                    "reasoning_valid": False,
                    "first_error_line": None,
                    "line_checks": [],
                    "brief_reason": "Verifier JSON parse failure",
                })
            return value

        raw = response.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        try:
            value = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            start, end = raw.find("{"), raw.rfind("}")
            if start < 0 or end <= start:
                return parse_failure("invalid_json")
            try:
                value = json.loads(raw[start:end + 1])
            except (json.JSONDecodeError, TypeError):
                return parse_failure("invalid_json")
        if not isinstance(value, dict) or not isinstance(value.get("score"), (int, float)):
            return parse_failure("invalid_schema")
        if isinstance(value["score"], bool) or not math.isfinite(float(value["score"])):
            return parse_failure("invalid_score")
        maximum = 10 if method == "M3" else 100
        if not 0 <= value["score"] <= maximum:
            return parse_failure("score_out_of_range")
        if method == "M3" and not isinstance(value.get("brief_reason"), str):
            return parse_failure("invalid_schema")
        if method == "M4":
            if not isinstance(value.get("final_answer_correct"), bool) or not isinstance(value.get("reasoning_valid"), bool):
                return parse_failure("invalid_schema")
            if not isinstance(value.get("line_checks"), list):
                return parse_failure("invalid_schema")
            first_error = value.get("first_error_line")
            if first_error is not None and (not isinstance(first_error, int) or first_error < 1):
                return parse_failure("invalid_schema")
        value["parse_failure"] = False
        value["parse_failure_reason"] = None
        return value

    @staticmethod
    def _majority_candidate(candidates: list[dict[str, Any]], *, discard_invalid: bool = False,
                            return_status: bool = False,
                            return_tie: bool = False) -> Any:
        groups: list[list[dict[str, Any]]] = []
        for candidate in candidates:
            answer = extract_final_answer(candidate["text"]).extracted_answer
            if discard_invalid and (answer is None or parse_math_answer(answer) is None):
                continue
            for group in groups:
                representative = extract_final_answer(group[0]["text"]).extracted_answer
                equal = equivalent_answers(answer, representative)
                if equal is True or (equal is None and answer is not None and representative is not None
                                     and answer.strip().casefold() == representative.strip().casefold()):
                    group.append(candidate)
                    break
            else:
                groups.append([candidate])
        if not groups:
            earliest = min(candidates, key=lambda item: item["sample_idx"])
            status = "no_valid_votes_parse_failure"
            if return_tie:
                return earliest, status, False
            return (earliest, status) if return_status else earliest
        winning_group = max(groups, key=lambda group: (len(group), -group[0]["sample_idx"]))
        winner = winning_group[0]
        highest_count = len(winning_group)
        tie_occurred = sum(len(group) == highest_count for group in groups) > 1
        if return_tie:
            return winner, "majority_vote", tie_occurred
        return (winner, "majority_vote") if return_status else winner

    def _append_experiment(self, record: dict[str, Any]) -> None:
        path = self.results_dir / "experiments.jsonl"
        with self._experiment_lock, path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
