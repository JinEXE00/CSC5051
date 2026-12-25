import tempfile
import unittest
from pathlib import Path

from src.budget import BudgetExceeded, BudgetManager
from src.cache import (
    StageCache,
    cache_key,
    content_hash,
    generation_identity,
    verification_identity,
)


class CacheAndBudgetTests(unittest.TestCase):
    def test_generation_key_ignores_method_and_candidate_count(self):
        identity = generation_identity(
            problem_id="p1", model="model-x", model_version="v1",
            generation_prompt="template", user_input="solve",
            system_prompt="sys", temperature=0.2, top_p=1.0,
            max_output_tokens=100, seed=7, sample_idx=0, extra_body={"thinking": {"type": "enabled"}},
        )
        m1 = {**identity, "method": "M1", "N": 4}
        m3 = {**identity, "method": "M3", "N": 4}
        m4 = {**identity, "method": "M4", "N": 4}
        self.assertEqual(cache_key("generation", m1), cache_key("generation", m3))
        self.assertEqual(cache_key("generation", m1), cache_key("generation", m4))
        self.assertEqual(cache_key("generation", m1), cache_key("generation", {**identity, "method": "M2", "N": 8}))

    def test_verification_key_is_pointwise_and_content_addressed(self):
        common = dict(model="verifier", model_version="1", prompt="score", parameters={"max_tokens": 30})
        a = verification_identity(candidate="candidate A", **common)
        same = verification_identity(candidate="candidate A", **common)
        b = verification_identity(candidate="candidate B", **common)
        self.assertEqual(a["candidate_hash"], content_hash("candidate A"))
        self.assertEqual(cache_key("verification", a), cache_key("verification", same))
        self.assertNotEqual(cache_key("verification", a), cache_key("verification", b))

    def test_stage_cache_persists(self):
        with tempfile.TemporaryDirectory() as temp:
            cache = StageCache(temp)
            cache.put("a" * 64, {"text": "answer", "latency_seconds": 1.25})
            self.assertEqual(StageCache(temp).get("a" * 64)["latency_seconds"], 1.25)

    def test_budget_reservation_and_settlement(self):
        with tempfile.TemporaryDirectory() as temp:
            budget = BudgetManager(Path(temp) / "budget.json", limit_usd=10,
                                   input_price_per_million=1_000_000,
                                   output_price_per_million=1_000_000)
            reservation = budget.reserve(4, 2)
            self.assertAlmostEqual(budget.summary()["reserved_usd"], 6)
            self.assertAlmostEqual(budget.settle(reservation, 3, 1), 4)
            self.assertAlmostEqual(budget.summary()["spent_usd"], 4)

    def test_budget_rejects_overcommit_before_dispatch(self):
        with tempfile.TemporaryDirectory() as temp:
            budget = BudgetManager(Path(temp) / "budget.json", limit_usd=5,
                                   input_price_per_million=1_000_000,
                                   output_price_per_million=1_000_000)
            budget.reserve(3, 1)
            with self.assertRaises(BudgetExceeded):
                budget.reserve(2, 1)

    def test_restart_keeps_spend_and_clears_dead_reservations(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "budget.json"
            first = BudgetManager(path, limit_usd=10,
                                  input_price_per_million=1_000_000,
                                  output_price_per_million=1_000_000)
            reservation = first.reserve(2, 1)
            first.settle(reservation, 1, 1)
            first.reserve(1, 1)
            resumed = BudgetManager(path, limit_usd=10,
                                    input_price_per_million=1_000_000,
                                    output_price_per_million=1_000_000)
            self.assertEqual(resumed.summary()["spent_usd"], 2)
            self.assertEqual(resumed.summary()["reserved_usd"], 0)


if __name__ == "__main__":
    unittest.main()
