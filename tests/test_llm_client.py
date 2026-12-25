import asyncio
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from src.budget import BudgetManager
from src.cache import StageCache
from src.llm_client import LLMClient


class LLMClientTests(unittest.TestCase):
    def make_client(self, temp: str, max_concurrency: int = 2, max_retries: int = 0):
        root = Path(temp)
        budget = BudgetManager(root / "budget.json", limit_usd=100,
                               input_price_per_million=1,
                               output_price_per_million=1)
        return LLMClient(
            base_url="https://example.invalid/v1", model="test-model", model_version=None,
            api_key_env="TEST_LLM_KEY", cache=StageCache(root / "cache"), budget=budget,
            results_dir=root / "results", max_concurrency=max_concurrency,
            timeout_seconds=1, max_retries=max_retries, max_input_tokens=20,
            max_output_tokens=10, retry_backoff_seconds=0,
            default_temperature=0.0, default_top_p=1.0,
        ), budget

    @staticmethod
    def call(client, identity, prompt="Solve"):
        return client.complete(stage="generation", identity=identity,
                               user_prompt=prompt, problem_id="p1", sample_idx=0,
                               max_output_tokens=5)

    @staticmethod
    def identity(prompt, marker):
        from src.cache import content_hash
        return {
            "model": "test-model", "model_version": None,
            "generation_prompt_hash": "template",
            "system_prompt_hash": content_hash(""),
            "input_hash": content_hash(prompt), "temperature": 0.0, "top_p": 1.0,
            "max_output_tokens": 5, "sample_idx": 0, "seed": None, "marker": marker,
            "extra_body": {},
        }

    def test_cache_hit_skips_second_api_call_and_keeps_original_latency(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"TEST_LLM_KEY": "dummy"}):
            client, budget = self.make_client(temp)
            identity = self.identity("Solve", "cache")
            calls = []
            def fake_post(*args):
                calls.append(1)
                return {"text": "42", "usage": {"input_tokens": 3, "output_tokens": 1}}
            with patch.object(client, "_post", side_effect=fake_post):
                first = asyncio.run(self.call(client, identity))
                second = asyncio.run(self.call(client, identity))
            self.assertEqual(len(calls), 1)
            self.assertFalse(first["cached"])
            self.assertTrue(second["cached"])
            self.assertEqual(second["latency_seconds"], first["latency_seconds"])
            self.assertEqual(second["service_latency_seconds"], first["service_latency_seconds"])
            self.assertEqual(second["cost_incurred_usd"], 0.0)
            requests = [
                json.loads(line)
                for line in (Path(temp) / "results" / "requests.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertGreaterEqual(requests[0]["latency_seconds"], requests[0]["service_latency_seconds"])
            self.assertAlmostEqual(budget.summary()["spent_usd"], 0.000004)

    def test_concurrency_is_bounded(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"TEST_LLM_KEY": "dummy"}):
            client, _ = self.make_client(temp, max_concurrency=2)
            active = 0
            peak = 0
            guard = threading.Lock()
            def fake_post(*args):
                nonlocal active, peak
                with guard:
                    active += 1
                    peak = max(peak, active)
                time.sleep(0.03)
                with guard:
                    active -= 1
                return {"text": "42", "usage": {"input_tokens": 1, "output_tokens": 1}}
            async def run_all():
                with patch.object(client, "_post", side_effect=fake_post):
                    await asyncio.gather(*[
                        client.complete(stage="generation", identity=self.identity("p", i),
                                        user_prompt="p", problem_id=f"p{i}",
                                        max_output_tokens=5, sample_idx=0)
                        for i in range(5)
                    ])
            asyncio.run(run_all())
            self.assertEqual(peak, 2)

    def test_retry_is_bounded_and_logs_success(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"TEST_LLM_KEY": "dummy"}):
            client, _ = self.make_client(temp, max_retries=1)
            calls = []
            def fake_post(*args):
                calls.append(1)
                if len(calls) == 1:
                    raise TimeoutError("temporary")
                return {"text": "done", "usage": {"input_tokens": 1, "output_tokens": 1}}
            with patch.object(client, "_post", side_effect=fake_post):
                result = asyncio.run(self.call(client, self.identity("Solve", "retry")))
            self.assertEqual(len(calls), 2)
            self.assertFalse(result["cached"])
            log = (Path(temp) / "results" / "requests.jsonl").read_text(encoding="utf-8")
            self.assertIn('"retry_count": 1', log)
            self.assertNotIn("dummy", log)

    def test_extra_body_is_forwarded_to_provider(self):
        with tempfile.TemporaryDirectory() as temp:
            client, _ = self.make_client(temp)
            class FakeResponse:
                def __enter__(self):
                    return self
                def __exit__(self, *_args):
                    return False
                def read(self):
                    return json.dumps({"choices": [{"message": {"content": "score"}}]}).encode()
            captured = {}
            def fake_urlopen(request, timeout):
                captured["body"] = json.loads(request.data.decode())
                captured["timeout"] = timeout
                return FakeResponse()
            with patch("urllib.request.urlopen", side_effect=fake_urlopen):
                client._post("dummy", "prompt", "system", None, 1.0, 16384,
                             {"thinking": {"type": "enabled"}, "reasoning_effort": "high"})
            self.assertEqual(captured["body"]["thinking"], {"type": "enabled"})
            self.assertEqual(captured["body"]["reasoning_effort"], "high")
            self.assertNotIn("temperature", captured["body"])
            self.assertEqual(captured["body"]["max_tokens"], 16384)


if __name__ == "__main__":
    unittest.main()
