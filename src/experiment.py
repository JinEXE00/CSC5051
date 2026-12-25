"""Budget-gated Milestone 5 smoke and pilot runner."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from src.budget import BudgetManager
from src.cache import StageCache
from src.llm_client import LLMClient, _load_project_env
from src.methods import MethodRunner
from src.prompts import PROMPT_HASHES


ROOT = Path(__file__).resolve().parents[1]
METHOD_ORDER = ("M0", "M1", "M2", "M3", "M4", "M5", "M6")


def _progress(current: int, total: int, label: str, started: float) -> None:
    width = 28
    filled = int(width * current / total) if total else width
    bar = "#" * filled + "-" * (width - filled)
    elapsed = time.monotonic() - started
    rate = current / elapsed if elapsed > 0 else 0.0
    eta = (total - current) / rate if rate > 0 else 0.0
    print(f"\r[{bar}] {current:>4}/{total:<4} {100 * current / total:5.1f}%  "
          f"elapsed {elapsed / 60:.1f}m  ETA {eta / 60:.1f}m  {label[:48]:<48}",
          end="\n" if current >= total else "", flush=True)


def load_config(path: str | Path = ROOT / "config.yaml") -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def config_errors(config: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    _load_project_env()
    for key in ("max_budget_usd", "max_concurrency", "timeout_seconds", "max_retries",
                "retry_backoff_seconds", "max_input_tokens_per_request"):
        value = config.get(key)
        if value is None or (isinstance(value, (int, float)) and value <= 0 and key != "max_retries"):
            errors.append(f"config.yaml: {key} must be set to a valid positive value")
    if not isinstance(config.get("max_retries"), int) or config.get("max_retries", -1) < 0:
        errors.append("config.yaml: max_retries must be a non-negative integer")
    for role in ("generator", "weak_verifier", "strong_verifier"):
        item = config.get("roles", {}).get(role, {})
        for key in ("base_url", "model_name", "api_key_env", "max_output_tokens"):
            if item.get(key) is None or item.get(key) == "":
                errors.append(f"config.yaml: roles.{role}.{key} must be set")
        url = str(item.get("base_url") or "")
        if url.endswith("/chat/completions"):
            errors.append(f"config.yaml: roles.{role}.base_url must omit /chat/completions (client appends it)")
        env_name = item.get("api_key_env")
        if env_name and not os.environ.get(env_name):
            errors.append(f".env/environment: {env_name} is missing or empty")
        for key in ("temperature", "top_p"):
            if item.get(key) is None:
                errors.append(f"config.yaml: roles.{role}.{key} must be explicitly fixed")
        pricing = item.get("pricing") or {}
        for key in ("input_usd_per_million_tokens", "output_usd_per_million_tokens", "recorded_date"):
            if pricing.get(key) is None:
                errors.append(f"config.yaml: roles.{role}.pricing.{key} must be set before API calls")
    prompts = config.get("prompts", {})
    hash_map = {
        "generation_hash": PROMPT_HASHES["generation"],
        "system_hash": PROMPT_HASHES["system"],
        "weak_verifier_hash": PROMPT_HASHES["weak_verifier"],
        "strong_verifier_hash": PROMPT_HASHES["strong_verifier"],
        "reflection_hash": PROMPT_HASHES["reflection"],
    }
    for key, expected in hash_map.items():
        if prompts.get(key) != expected:
            errors.append(f"config.yaml: prompts.{key} does not match src/prompts.py")
    return errors


def make_clients(config: dict[str, Any], output_dir: Path) -> tuple[dict[str, LLMClient], BudgetManager]:
    budget = BudgetManager(
        ROOT / config["paths"]["budget_state"],
        limit_usd=float(config["max_budget_usd"]),
        input_price_per_million=0.0,
        output_price_per_million=0.0,
    )
    cache = StageCache(ROOT / config["paths"]["cache"])
    clients: dict[str, LLMClient] = {}
    for role, item in config["roles"].items():
        pricing = item["pricing"]
        clients[role] = LLMClient(
            base_url=item["base_url"], model=item["model_name"],
            model_version=item.get("model_version"), api_key_env=item["api_key_env"],
            cache=cache, budget=budget, results_dir=output_dir,
            max_concurrency=int(config["max_concurrency"]),
            timeout_seconds=float(config["timeout_seconds"]),
            max_retries=int(config["max_retries"]),
            max_input_tokens=int(config["max_input_tokens_per_request"]),
            max_output_tokens=int(item["max_output_tokens"]),
            retry_backoff_seconds=float(config["retry_backoff_seconds"]),
            extra_body=item.get("extra_body") or {},
            input_price_per_million=float(pricing["input_usd_per_million_tokens"]),
            output_price_per_million=float(pricing["output_usd_per_million_tokens"]),
            default_temperature=item.get("temperature"), default_top_p=item.get("top_p"),
        )
    return clients, budget


def _pilot_rows(rows: list[dict[str, Any]], count: int = 5) -> list[dict[str, Any]]:
    selected = []
    for dataset in ("gsm8k", "math500", "aime"):
        subset = [row for row in rows if row["dataset"] == dataset]
        subset.sort(key=lambda row: hashlib.sha256(
            f"pilot-v1:{row['problem_id']}".encode("utf-8")).digest())
        selected.extend(subset[:count])
    return selected


async def run_stage(stage: str, config: dict[str, Any]) -> dict[str, float]:
    if stage not in {"smoke", "pilot", "full"}:
        raise ValueError("stage must be smoke, pilot, or full")
    output_dir = ROOT / config["paths"]["results"] / stage
    clients, budget = make_clients(config, output_dir)
    runner = MethodRunner(clients, output_dir)
    dataset_path = config["datasets"]["smoke" if stage == "smoke" else "eval"]
    rows = [json.loads(line) for line in (ROOT / dataset_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    problems = rows if stage in {"smoke", "full"} else _pilot_rows(rows, 5)
    if stage == "full" and len(problems) != 90:
        raise ValueError(f"Full stage expects exactly 90 frozen problems, found {len(problems)} in {dataset_path}")
    if stage == "pilot":
        (output_dir / "pilot_ids.json").write_text(
            json.dumps([row["problem_id"] for row in problems], indent=2) + "\n", encoding="utf-8"
        )
    run_ids = config["run_ids"] if stage in {"pilot", "full"} else config["run_ids"][:1]
    seeds = config["seeds"] if stage in {"pilot", "full"} else config["seeds"][:1]
    completed: set[tuple[str, str, int]] = set()
    experiment_log = output_dir / "experiments.jsonl"
    if stage == "full" and experiment_log.exists():
        for line in experiment_log.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            completed.add((row["problem_id"], row["method"], int(row["run_id"])))
    generation_role = config["roles"]["generator"]
    generation_options = {
        "temperature": generation_role["temperature"],
        "top_p": generation_role["top_p"],
        "max_output_tokens": generation_role["max_output_tokens"],
    }
    planned = sum(
        1 for problem in problems for run_index, _ in enumerate(run_ids)
        for method in METHOD_ORDER
        if config["methods"].get(method, {}).get("enabled", False)
        and not (method == "M0" and run_index > 0)
    )
    progress = 0
    started = time.monotonic()
    print(f"Starting {stage}: {len(problems)} problems, {len(run_ids)} runs, "
          f"{planned} method records; output: {output_dir}")
    for problem in problems:
        for run_index, run_id in enumerate(run_ids):
            seed = seeds[run_index] if run_index < len(seeds) else None
            for method in METHOD_ORDER:
                if method == "M0" and run_index > 0:
                    continue
                method_config = config["methods"].get(method, {})
                if method_config.get("enabled", False):
                    key = (problem["problem_id"], method, int(run_id))
                    if stage != "full" or key not in completed:
                        await runner.run(method, problem, run_id=run_id, seed=seed,
                                         generation_options=generation_options)
                    progress += 1
                    _progress(progress, planned,
                              f"{problem['problem_id']} | run {run_id} | {method}", started)
    return budget.summary()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "smoke", "pilot", "full"), nargs="?", default="preflight")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    errors = config_errors(config)
    if errors:
        print("Preflight blocked; no API requests were sent:")
        for error in errors:
            print(f"- {error}")
        return 2
    if args.stage == "preflight":
        print("Preflight passed. Configuration is ready for the selected experiment stage.")
        return 0
    summary = asyncio.run(run_stage(args.stage, config))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
