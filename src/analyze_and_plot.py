"""Summarize per-method experiment logs and plot cost/latency Pareto views."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


COMPARISON_START = "<!-- M6_COMPARISON_START -->"
COMPARISON_END = "<!-- M6_COMPARISON_END -->"


def read_experiments(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)
    summary = []
    for method in sorted(grouped):
        items = grouped[method]
        summary.append({
            "method": method,
            "n": len(items),
            "accuracy": mean(bool(item.get("is_correct", False)) for item in items),
            "mean_cost_usd": mean(float(item.get("total_cost_usd", 0.0)) for item in items),
            "mean_latency_seconds": mean(float(item.get("end_to_end_latency_seconds", 0.0)) for item in items),
            "early_stop_rate": mean(bool(item.get("early_stopped", False)) for item in items),
        })
    return summary


def write_summary(summary: list[dict[str, Any]], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fields = ["method", "n", "accuracy", "mean_cost_usd", "mean_latency_seconds", "early_stop_rate"]
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)


def plot_pareto(summary: list[dict[str, Any]], figures_dir: str | Path) -> None:
    target = Path(figures_dir)
    target.mkdir(parents=True, exist_ok=True)
    for metric, label, filename in (
        ("mean_cost_usd", "Mean method cost per question (USD)", "fig1_pareto_cost.png"),
        ("mean_latency_seconds", "Mean end-to-end latency per question (seconds)", "fig2_pareto_latency.png"),
    ):
        fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
        for row in summary:
            is_m6 = row["method"] == "M6"
            ax.scatter(row[metric], row["accuracy"], s=130 if is_m6 else 65,
                       marker="*" if is_m6 else "o", label=row["method"],
                       zorder=3 if is_m6 else 2)
            ax.annotate(row["method"], (row[metric], row["accuracy"]),
                        xytext=(5, 5), textcoords="offset points")
        ax.set_xlabel(label)
        ax.set_ylabel("Accuracy")
        ax.set_ylim(-0.03, 1.03)
        ax.set_title("M6 Adaptive-SC (3+4) vs M1/M2 and other methods")
        ax.grid(True, alpha=0.25)
        if summary:
            ax.legend(title="Method", ncol=2)
        fig.savefig(target / filename, dpi=160)
        plt.close(fig)


def update_report(summary: list[dict[str, Any]], report_path: str | Path) -> None:
    path = Path(report_path)
    text = path.read_text(encoding="utf-8")
    lookup = {row["method"]: row for row in summary}
    methods = ["M1", "M2", "M6"]
    if all(method in lookup for method in methods):
        lines = [
            "| Method | n | Accuracy | Mean cost / question (USD) | Mean end-to-end latency / question (s) | M6 early-stop rate |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for method in methods:
            row = lookup[method]
            early = f"{row['early_stop_rate']:.3f}" if method == "M6" else "—"
            lines.append(
                f"| {method} | {row['n']} | {row['accuracy']:.3f} | "
                f"{row['mean_cost_usd']:.6f} | {row['mean_latency_seconds']:.3f} | {early} |"
            )
        block = "\n".join(lines)
    else:
        block = "Experiment metrics are pending real M1, M2, and M6 records in `results/experiments.jsonl`."
    start = text.index(COMPARISON_START) + len(COMPARISON_START)
    end = text.index(COMPARISON_END, start)
    path.write_text(text[:start] + "\n" + block + "\n" + text[end:], encoding="utf-8")


def analyze(experiments_path: str | Path = "results/experiments.jsonl",
            summary_path: str | Path = "results/summary.csv",
            figures_dir: str | Path = "figures",
            report_path: str | Path = "REPORT.md") -> list[dict[str, Any]]:
    rows = read_experiments(experiments_path)
    summary = summarize(rows)
    write_summary(summary, summary_path)
    plot_pareto(summary, figures_dir)
    update_report(summary, report_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", default="results/experiments.jsonl")
    parser.add_argument("--summary", default="results/summary.csv")
    parser.add_argument("--figures", default="figures")
    parser.add_argument("--report", default="REPORT.md")
    args = parser.parse_args()
    summary = analyze(args.experiments, args.summary, args.figures, args.report)
    print(f"Summarized {sum(row['n'] for row in summary)} method records across {len(summary)} methods.")


if __name__ == "__main__":
    main()
