import tempfile
import unittest
from pathlib import Path

from src.analyze_and_plot import analyze


class AnalyzeAndPlotTests(unittest.TestCase):
    def test_m6_is_reported_and_plotted_against_m1_m2(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            experiments = root / "experiments.jsonl"
            rows = [
                {"method": "M1", "is_correct": True, "total_cost_usd": 0.04,
                 "end_to_end_latency_seconds": 4.0, "early_stopped": False},
                {"method": "M2", "is_correct": True, "total_cost_usd": 0.08,
                 "end_to_end_latency_seconds": 7.0, "early_stopped": False},
                {"method": "M6", "is_correct": False, "total_cost_usd": 0.03,
                 "end_to_end_latency_seconds": 2.5, "early_stopped": True},
            ]
            experiments.write_text("".join(__import__("json").dumps(row) + "\n" for row in rows), encoding="utf-8")
            report = root / "REPORT.md"
            report.write_text(
                "# Report\n<!-- M6_COMPARISON_START -->\nPending\n<!-- M6_COMPARISON_END -->\n",
                encoding="utf-8",
            )
            summary = analyze(experiments, root / "summary.csv", root / "figures", report)
            self.assertEqual({row["method"] for row in summary}, {"M1", "M2", "M6"})
            self.assertIn("| M6 | 1 | 0.000 | 0.030000 | 2.500 | 1.000 |", report.read_text(encoding="utf-8"))
            self.assertTrue((root / "figures" / "fig1_pareto_cost.png").is_file())
            self.assertTrue((root / "figures" / "fig2_pareto_latency.png").is_file())


if __name__ == "__main__":
    unittest.main()
