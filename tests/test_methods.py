import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from src.budget import BudgetManager
from src.cache import StageCache
from src.methods import MethodRunner, _parallel_generation_wall_time
from src.llm_client import LLMClient
from src.prompts import (
    GENERATION_PROMPT, STRONG_VERIFIER_PROMPT, WEAK_VERIFIER_PROMPT,
    PROMPT_HASHES,
)


def make_client(root, model, max_tokens=256):
    return LLMClient(
        base_url="https://mock.invalid/v1", model=model, model_version="test-v1",
        api_key_env="TEST_KEY", cache=StageCache(Path(root) / "cache"),
        budget=BudgetManager(Path(root) / "budget.json", limit_usd=10,
                             input_price_per_million=1,
                             output_price_per_million=1),
        results_dir=Path(root) / "results", max_concurrency=8,
        timeout_seconds=1, max_retries=0, max_input_tokens=20000,
        max_output_tokens=max_tokens,
    )


class MethodTests(unittest.TestCase):
    def test_generator_output_token_limit_is_2048(self):
        config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))
        self.assertEqual(config["roles"]["generator"]["max_output_tokens"], 2048)

    def test_parallel_generation_wall_time_uses_concurrency_waves_not_method_batches(self):
        latencies = [1, 7, 3, 5, 2, 8, 4, 6]
        candidates = [
            {"sample_idx": index, "service_latency_seconds": latency}
            for index, latency in enumerate(latencies)
        ]
        self.assertEqual(_parallel_generation_wall_time(candidates[:4], 4), 7)
        # All eight candidates fit in one concurrency wave: do not add the
        # N=4 prefix's max to the added four candidates' max.
        self.assertEqual(_parallel_generation_wall_time(candidates, 8), 8)
        # With concurrency four, eight requests require two waves.
        self.assertEqual(_parallel_generation_wall_time(candidates, 4), 15)
        self.assertEqual(_parallel_generation_wall_time(candidates[:4], 2), 12)

    def test_prompts_are_versioned_and_encode_verifier_distinction(self):
        self.assertEqual(len(PROMPT_HASHES["generation"]), 64)
        self.assertIn("Do not solve the whole problem again", WEAK_VERIFIER_PROMPT)
        self.assertIn("every non-empty reasoning line in order", STRONG_VERIFIER_PROMPT)
        self.assertIn("line_checks", STRONG_VERIFIER_PROMPT)
        self.assertIn("{question}", GENERATION_PROMPT)

    def test_m1_m2_m3_m4_share_prefix_and_keep_size_specific_latency(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"TEST_KEY": "mock"}):
            generator = make_client(temp, "qwen")
            weak = make_client(temp, "qwen")
            strong = make_client(temp, "deepseek", 16384)
            gen_calls = []
            weak_calls = []
            strong_calls = []
            def gen_post(_key, prompt, *_args):
                gen_calls.append(prompt)
                if "Review your initial solution" in prompt:
                    return {"text": "Checked.\nFinal answer: 42", "usage": {"input_tokens": 20, "output_tokens": 6}}
                return {"text": f"Step {len(gen_calls)}: calculate.\nFinal answer: 42", "usage": {"input_tokens": 15, "output_tokens": 6}}
            def weak_post(_key, prompt, *_args):
                weak_calls.append(prompt)
                return {"text": '{"score": 8, "brief_reason": "Consistent arithmetic and answer."}',
                        "usage": {"input_tokens": 15, "output_tokens": 10}}
            def strong_post(_key, prompt, *_args):
                strong_calls.append(prompt)
                return {"text": '{"score": 90, "final_answer_correct": true, "reasoning_valid": true, '
                                '"first_error_line": null, "line_checks": [{"line": 1, "status": "valid", "issue": null}], '
                                '"brief_reason": "The derivation and final answer check out."}',
                        "usage": {"input_tokens": 15, "output_tokens": 20}}
            clients = {"generator": generator, "weak_verifier": weak, "strong_verifier": strong}
            runner = MethodRunner(clients, Path(temp) / "results")
            options = {"temperature": 0.7, "top_p": 1.0, "max_output_tokens": 256}
            problem = {"problem_id": "p1", "dataset": "gsm8k", "question": "What is 6 times 7?", "reference_answer": "42"}
            with patch.object(generator, "_post", side_effect=gen_post), \
                 patch.object(weak, "_post", side_effect=weak_post), \
                 patch.object(strong, "_post", side_effect=strong_post):
                m1 = asyncio.run(runner.run("M1", problem, run_id=11, seed=11, generation_options=options))
                m2 = asyncio.run(runner.run("M2", problem, run_id=11, seed=11, generation_options=options))
                m3 = asyncio.run(runner.run("M3", problem, run_id=11, seed=11, generation_options=options))
                m4 = asyncio.run(runner.run("M4", problem, run_id=11, seed=11, generation_options=options))
                m3_cached = asyncio.run(runner.run("M3", problem, run_id=11, seed=11, generation_options=options))
                m4_cached = asyncio.run(runner.run("M4", problem, run_id=11, seed=11, generation_options=options))
            self.assertEqual(len(gen_calls), 8)
            self.assertEqual(len(weak_calls), 4)
            self.assertEqual(len(strong_calls), 4)
            self.assertEqual(m1["candidate_ids"], m2["candidate_ids"][:4])
            self.assertEqual(m1["candidate_ids"], m3["candidate_ids"])
            self.assertEqual(m1["candidate_ids"], m4["candidate_ids"])
            self.assertEqual(m1["candidate_pool_id"], m3["candidate_pool_id"])
            self.assertEqual(m1["candidate_pool_id"], m4["candidate_pool_id"])
            self.assertTrue(m1["generation_latency_seconds"] > 0)
            self.assertEqual(m2["generation_latency_seconds"],
                             runner.pool_latencies.get(m2["candidate_pool_id"], 8))
            self.assertEqual(runner.pool_latencies.get(m1["candidate_pool_id"], 4),
                             m1["generation_latency_seconds"])
            request_rows = [
                json.loads(line)
                for line in (Path(temp) / "results" / "requests.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            request_by_idx = {
                row["sample_idx"]: row for row in request_rows
                if row["stage"] == "generation"
            }
            prefix = [
                {"sample_idx": index,
                 "service_latency_seconds": request_by_idx[index]["service_latency_seconds"]}
                for index in range(4)
            ]
            full_pool = [
                {"sample_idx": index,
                 "service_latency_seconds": request_by_idx[index]["service_latency_seconds"]}
                for index in range(8)
            ]
            self.assertAlmostEqual(
                m1["generation_latency_seconds"],
                _parallel_generation_wall_time(prefix, generator.max_concurrency),
            )
            self.assertAlmostEqual(
                m2["generation_latency_seconds"],
                _parallel_generation_wall_time(full_pool, generator.max_concurrency),
            )
            self.assertEqual(m3["generation_latency_seconds"], m1["generation_latency_seconds"])
            self.assertEqual(m4["generation_latency_seconds"], m1["generation_latency_seconds"])
            for record in (m3, m4):
                self.assertTrue(all(
                    item["service_latency_seconds"] is not None
                    and item["latency_seconds"] >= item["service_latency_seconds"]
                    for item in record["verifier_scores"]
                ))
                self.assertAlmostEqual(
                    record["verification_latency_seconds"],
                    _parallel_generation_wall_time(
                        record["verifier_scores"], weak.max_concurrency
                        if record["method"] == "M3" else strong.max_concurrency
                    ),
                )
            self.assertTrue(all(item["cached"] for item in m3_cached["verifier_scores"]))
            self.assertTrue(all(item["cached"] for item in m4_cached["verifier_scores"]))
            self.assertEqual(m3_cached["verification_latency_seconds"],
                             m3["verification_latency_seconds"])
            self.assertEqual(m4_cached["verification_latency_seconds"],
                             m4["verification_latency_seconds"])
            self.assertGreaterEqual(m3["end_to_end_latency_seconds"], m3["generation_latency_seconds"])
            self.assertEqual(m3["verifier_scores"][0]["score"], 8)
            self.assertEqual(m4["verifier_scores"][0]["score"], 90)
            self.assertTrue(m4["is_correct"])

    def test_verifier_json_salvages_outer_object_and_records_parse_failure_fallback(self):
        recovered = MethodRunner._parse_verifier_json(
            'Verifier note: {"score": 8, "brief_reason": "ok"} done', "M3"
        )
        self.assertEqual(recovered["score"], 8)
        self.assertFalse(recovered["parse_failure"])
        for method in ("M3", "M4"):
            fallback = MethodRunner._parse_verifier_json("not valid JSON at all", method)
            self.assertEqual(fallback["score"], 0)
            self.assertTrue(fallback["parse_failure"])
            self.assertEqual(fallback["parse_failure_reason"], "invalid_json")

    def test_m4_malformed_verifier_response_does_not_abort_experiment(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"TEST_KEY": "mock"}):
            generator = make_client(temp, "qwen")
            strong = make_client(temp, "deepseek", 16384)
            with patch.object(generator, "_post", return_value={
                "text": "Work.\\nFinal answer: 42",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }), patch.object(strong, "_post", return_value={
                "text": "truncated {\\\"score\\\":",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }):
                runner = MethodRunner(
                    {"generator": generator, "strong_verifier": strong},
                    Path(temp) / "results",
                )
                record = asyncio.run(runner.run(
                    "M4",
                    {"problem_id": "bad-json", "dataset": "gsm8k", "question": "6 times 7?", "reference_answer": "42"},
                    run_id=4, seed=4,
                    generation_options={"temperature": 0.7, "top_p": 1.0, "max_output_tokens": 256},
                ))
            self.assertEqual(record["verifier_parse_failure_count"], 4)
            self.assertTrue(all(item["assessment"]["parse_failure"] for item in record["verifier_scores"]))
            self.assertEqual(record["selected_candidate_id"], record["candidate_ids"][0])
            saved = json.loads((Path(temp) / "results" / "experiments.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(saved["verifier_parse_failure_count"], 4)

    def test_m1_m2_discard_invalid_votes_and_record_ties(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"TEST_KEY": "mock"}):
            generator = make_client(temp, "qwen")

            def gen_post(_key, _prompt, _system, _temperature, _top_p, _limit, _extra, candidate_seed):
                answers = {
                    100: "No final answer.", 101: "Final answer: 42",
                    102: "Final answer: 7", 103: "No final answer.",
                    104: "Final answer: 7", 105: "Final answer: 42",
                    106: "No final answer.", 107: "No final answer.",
                }
                if 100 <= candidate_seed <= 107:
                    text = answers[candidate_seed]
                else:
                    text = "No final answer."
                return {"text": text, "usage": {"input_tokens": 10, "output_tokens": 4}}

            runner = MethodRunner({"generator": generator}, Path(temp) / "results")
            options = {"temperature": 0.7, "top_p": 1.0, "max_output_tokens": 256}
            with patch.object(generator, "_post", side_effect=gen_post):
                m1 = asyncio.run(runner.run(
                    "M1", {"problem_id": "votes", "dataset": "gsm8k", "question": "q", "reference_answer": "42"},
                    run_id=10, seed=100, generation_options=options,
                ))
                m2 = asyncio.run(runner.run(
                    "M2", {"problem_id": "votes", "dataset": "gsm8k", "question": "q", "reference_answer": "42"},
                    run_id=10, seed=100, generation_options=options,
                ))
                all_bad_m1 = asyncio.run(runner.run(
                    "M1", {"problem_id": "all-bad", "dataset": "gsm8k", "question": "q", "reference_answer": "42"},
                    run_id=20, seed=200, generation_options=options,
                ))
                all_bad_m2 = asyncio.run(runner.run(
                    "M2", {"problem_id": "all-bad", "dataset": "gsm8k", "question": "q", "reference_answer": "42"},
                    run_id=20, seed=200, generation_options=options,
                ))
            self.assertEqual(m1["final_answer"], "42")
            self.assertEqual(m2["final_answer"], "42")
            self.assertTrue(m1["tie_occurred"])
            self.assertTrue(m2["tie_occurred"])
            for record in (all_bad_m1, all_bad_m2):
                self.assertEqual(record["selection_status"], "no_valid_votes_parse_failure")
                self.assertEqual(record["parse_status"], "parse_failure")
                self.assertFalse(record["is_correct"])

    def test_m2_reuses_m1_prefix_and_generates_only_four_new_candidates(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"TEST_KEY": "mock"}):
            generator = make_client(temp, "qwen")
            calls = []
            def gen_post(_key, prompt, *_args):
                calls.append(prompt)
                return {"text": "Final answer: 42", "usage": {"input_tokens": 10, "output_tokens": 4}}
            runner = MethodRunner({"generator": generator}, Path(temp) / "results")
            options = {"temperature": 0.7, "top_p": 1.0, "max_output_tokens": 256}
            problem = {"problem_id": "p2", "dataset": "gsm8k", "question": "6 times 7?", "reference_answer": "42"}
            with patch.object(generator, "_post", side_effect=gen_post):
                m1 = asyncio.run(runner.run("M1", problem, run_id=22, seed=22, generation_options=options))
                m2 = asyncio.run(runner.run("M2", problem, run_id=22, seed=22, generation_options=options))
            self.assertEqual(len(calls), 8)
            self.assertEqual(m1["candidate_ids"], m2["candidate_ids"][:4])
            self.assertEqual(m1["candidate_pool_id"], m2["candidate_pool_id"])

    def test_m0_and_m5_mock_paths(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"TEST_KEY": "mock"}):
            generator = make_client(temp, "qwen")
            calls = []
            def gen_post(_key, prompt, *_args):
                calls.append(prompt)
                if "Review your initial solution" in prompt:
                    return {"text": "Checked the work.\nFinal answer: 42", "usage": {"input_tokens": 18, "output_tokens": 6}}
                return {"text": "Compute 6 times 7.\nFinal answer: 42", "usage": {"input_tokens": 12, "output_tokens": 6}}
            runner = MethodRunner({"generator": generator}, Path(temp) / "results")
            options = {"temperature": 0.7, "top_p": 1.0, "max_output_tokens": 256}
            problem = {"problem_id": "p3", "dataset": "gsm8k", "question": "What is 6 times 7?", "reference_answer": "42"}
            with patch.object(generator, "_post", side_effect=gen_post):
                m0 = asyncio.run(runner.run("M0", problem, run_id=33, seed=33, generation_options=options))
                m5 = asyncio.run(runner.run("M5", problem, run_id=33, seed=33, generation_options=options))
                m5_cached = asyncio.run(runner.run("M5", problem, run_id=33, seed=33, generation_options=options))
            self.assertTrue(m0["is_correct"])
            self.assertTrue(m5["is_correct"])
            self.assertEqual(m5["initial_answer"], "42")
            self.assertEqual(m5["revised_answer"], "42")
            self.assertIsNotNone(m5["reflection_response"])
            self.assertGreater(m5["reflection_latency_seconds"], 0)
            self.assertEqual(m5_cached["reflection_latency_seconds"],
                             m5["reflection_latency_seconds"])
            reflection_requests = [
                json.loads(line)
                for line in (Path(temp) / "results" / "requests.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            reflection_request = next(row for row in reflection_requests if row["stage"] == "reflection")
            self.assertEqual(m5["reflection_latency_seconds"],
                             reflection_request["service_latency_seconds"])

    def test_m6_early_stop_reuses_three_candidates_without_calls(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"TEST_KEY": "mock"}):
            generator = make_client(temp, "qwen")
            calls = []
            def gen_post(_key, _prompt, _system, _temperature, _top_p, _limit, _extra, candidate_seed):
                calls.append(candidate_seed)
                index = candidate_seed - 44
                return {"text": f"Step {index}: work.\nFinal answer: {42 if index < 7 else 9}",
                        "usage": {"input_tokens": 10, "output_tokens": 5}}
            runner = MethodRunner({"generator": generator}, Path(temp) / "results")
            options = {"temperature": 0.7, "top_p": 1.0, "max_output_tokens": 256}
            problem = {"problem_id": "p6a", "dataset": "gsm8k", "question": "6 times 7?", "reference_answer": "42"}
            with patch.object(generator, "_post", side_effect=gen_post):
                m2 = asyncio.run(runner.run("M2", problem, run_id=44, seed=44, generation_options=options))
                calls_after_m2 = len(calls)
                m6 = asyncio.run(runner.run("M6", problem, run_id=44, seed=44, generation_options=options))
            self.assertEqual(calls_after_m2, 8)
            self.assertEqual(len(calls), calls_after_m2)
            self.assertTrue(m6["early_stopped"])
            self.assertEqual(len(m6["candidate_ids"]), 3)
            self.assertEqual(len(m6["candidate_pool_candidate_ids"]), 7)
            self.assertEqual(m6["candidate_pool_id"], m2["candidate_pool_id"])
            requests = [__import__('json').loads(line) for line in (Path(temp) / "results" / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
            by_idx = {row["sample_idx"]: row for row in requests if row["stage"] == "generation"}
            self.assertAlmostEqual(m6["generation_latency_seconds"],
                                   max(by_idx[i]["service_latency_seconds"] for i in range(3)))
            self.assertAlmostEqual(m6["total_cost_usd"], sum(by_idx[i]["estimated_cost_usd"] for i in range(3)))

    def test_m6_fallback_discards_bad_answers_and_ties_to_lowest_index(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"TEST_KEY": "mock"}):
            generator = make_client(temp, "qwen")
            calls = []
            answers = {0: "1", 1: "2", 2: None, 3: "7", 4: "8", 5: "7", 6: "8", 7: "99"}
            def gen_post(_key, _prompt, _system, _temperature, _top_p, _limit, _extra, candidate_seed):
                calls.append(candidate_seed)
                index = candidate_seed - 55
                answer = answers[index]
                text = "No clear answer." if answer is None else f"Reasoning {index}.\nFinal answer: {answer}"
                return {"text": text, "usage": {"input_tokens": 10, "output_tokens": 5}}
            runner = MethodRunner({"generator": generator}, Path(temp) / "results")
            options = {"temperature": 0.7, "top_p": 1.0, "max_output_tokens": 256}
            problem = {"problem_id": "p6b", "dataset": "gsm8k", "question": "Give a number.", "reference_answer": "7"}
            with patch.object(generator, "_post", side_effect=gen_post):
                asyncio.run(runner.run("M2", problem, run_id=55, seed=55, generation_options=options))
                before = len(calls)
                m6 = asyncio.run(runner.run("M6", problem, run_id=55, seed=55, generation_options=options))
            self.assertEqual(len(calls), before)
            self.assertFalse(m6["early_stopped"])
            self.assertEqual(m6["final_answer"], "7")
            self.assertTrue(m6["selected_candidate_id"].endswith("candidate-03"))
            requests = [__import__('json').loads(line) for line in (Path(temp) / "results" / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
            by_idx = {row["sample_idx"]: row for row in requests if row["stage"] == "generation"}
            expected_latency = max(by_idx[i]["service_latency_seconds"] for i in range(3)) + max(by_idx[i]["service_latency_seconds"] for i in range(3, 7))
            self.assertAlmostEqual(m6["generation_latency_seconds"], expected_latency)
            self.assertAlmostEqual(m6["total_cost_usd"], sum(by_idx[i]["estimated_cost_usd"] for i in range(7)))

    def test_m6_missing_cache_stops_without_api_request(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"TEST_KEY": "mock"}):
            generator = make_client(temp, "qwen")
            calls = []
            def gen_post(*args):
                calls.append(args)
                return {"text": "Final answer: 42", "usage": {"input_tokens": 1, "output_tokens": 1}}
            runner = MethodRunner({"generator": generator}, Path(temp) / "results")
            options = {"temperature": 0.7, "top_p": 1.0, "max_output_tokens": 256}
            problem = {"problem_id": "p6c", "dataset": "gsm8k", "question": "6 times 7?", "reference_answer": "42"}
            with patch.object(generator, "_post", side_effect=gen_post):
                with self.assertRaisesRegex(RuntimeError, "No API request was sent"):
                    asyncio.run(runner.run("M6", problem, run_id=66, seed=66, generation_options=options))
            self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
