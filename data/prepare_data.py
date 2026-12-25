"""Build the frozen evaluation and smoke datasets from data/raw snapshots."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SEED = 5051
SOURCES = {
    "gsm8k": "openai/gsm8k, main config, test split",
    "math500": "HuggingFaceH4/MATH-500, test split",
    "aime": "AI-MO/aimo-validation-aime, train split",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError(f"No records in {path}")
    return rows


def rank(seed: int, key: str) -> bytes:
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()


def gsm_reference(answer: str) -> str:
    matches = re.findall(r"####\s*(.+?)\s*$", answer, flags=re.MULTILINE)
    return matches[-1].strip() if matches else ""


def record(problem_id: str, dataset: str, split: str, source_id: str, question: str,
           reference: str, tier: str, metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "problem_id": problem_id,
        "dataset": dataset,
        "split": split,
        "source_id": source_id,
        "question": question.strip(),
        "reference_answer": reference.strip(),
        "difficulty_tier": tier,
        "metadata": metadata,
    }


def build() -> tuple[list[dict[str, Any]], dict[str, str]]:
    gsm = read_jsonl(RAW / "gsm8k_test.jsonl")
    math = read_jsonl(RAW / "math500_test.jsonl")
    aime = read_jsonl(RAW / "aime.jsonl")
    raw_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(RAW.glob("*.jsonl"))
    }

    gsm_selected = sorted(gsm, key=lambda r: rank(SEED, r["question"]))[:30]
    math_by_level = {
        level: sorted((r for r in math if int(r["level"]) == level),
                      key=lambda r: rank(SEED, r["unique_id"]))[:15]
        for level in (4, 5)
    }
    # Freeze two complete, explicitly identified contests: AIME 2023 I and 2024 I.
    aime_selected = []
    for row in aime:
        match = re.search(r"/(\d{4})_AIME_(I|II)_Problems/Problem_(\d+)$", row["url"])
        if match and match.group(1) in {"2023", "2024"} and match.group(2) == "I":
            aime_selected.append((int(match.group(3)), row, match))
    aime_selected.sort(key=lambda item: item[0])

    records: list[dict[str, Any]] = []
    gsm_indices = {id(row): i for i, row in enumerate(gsm)}
    for row in gsm_selected:
        source_id = f"test/{gsm_indices[id(row)]}"
        records.append(record(f"gsm8k-{source_id}", "gsm8k", "test", source_id,
                              row["question"], gsm_reference(row["answer"]), "easy",
                              {"source_dataset": SOURCES["gsm8k"], "selection_seed": SEED}))
    for level in (4, 5):
        for row in math_by_level[level]:
            source_id = row["unique_id"]
            records.append(record(f"math500-{source_id}", "math500", "test", source_id,
                                  row["problem"], row["answer"], "medium",
                                  {"source_dataset": SOURCES["math500"],
                                   "subject": row["subject"], "level": level,
                                   "selection_seed": SEED}))
    if len(aime_selected) != 30:
        raise ValueError(f"Expected 30 AIME 2023/2024 I rows, found {len(aime_selected)}")
    for number, row, match in aime_selected:
        source_id = f"{match.group(1)} AIME {match.group(2)} Problem {number}"
        records.append(record(f"aime-{match.group(1)}-{match.group(2)}-{number:02}",
                              "aime", "train", source_id, row["problem"], row["answer"], "hard",
                              {"source_dataset": SOURCES["aime"], "year": 2024,
                               "session": "I", "problem_number": number}))
    return records, raw_hashes


def validate(records: list[dict[str, Any]]) -> None:
    if len(records) != 90:
        raise ValueError(f"Expected 90 records, got {len(records)}")
    ids = [r["problem_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate problem_id")
    expected = {"gsm8k": 30, "math500": 30, "aime": 30}
    counts = {name: sum(r["dataset"] == name for r in records) for name in expected}
    if counts != expected:
        raise ValueError(f"Unexpected dataset counts: {counts}")
    tiers = {name: sum(r["difficulty_tier"] == name for r in records)
             for name in ("easy", "medium", "hard")}
    if tiers != {"easy": 30, "medium": 30, "hard": 30}:
        raise ValueError(f"Unexpected tier counts: {tiers}")
    if any(not r["question"].strip() or not r["reference_answer"].strip() for r in records):
        raise ValueError("Empty question or reference answer")
    for row in records:
        if row["dataset"] == "aime":
            answer = int(row["reference_answer"])
            if not 0 <= answer <= 999:
                raise ValueError(f"AIME answer out of range for {row['problem_id']}")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    records, raw_hashes = build()
    validate(records)
    smoke = []
    for dataset in ("gsm8k", "math500", "aime"):
        smoke.extend([r for r in records if r["dataset"] == dataset][:2])
    write_jsonl(ROOT / "data" / "eval_90.jsonl", records)
    write_jsonl(ROOT / "data" / "smoke_6.jsonl", smoke)
    manifest = {
        "selection_seed": SEED,
        "sources": SOURCES,
        "selection": {
            "gsm8k": "30 records ranked by SHA-256(seed:question), seed=5051",
            "math500": "15 records each from levels 4 and 5, ranked by SHA-256(seed:unique_id), seed=5051",
            "aime": "All 15 problems each from 2023 AIME I and 2024 AIME I; source split contains 2022-2024 AIME I only",
        },
        "raw_file_sha256": raw_hashes,
        "counts": {"eval_90": 90, "smoke_6": 6},
    }
    (ROOT / "data" / "source_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Wrote data/eval_90.jsonl (90) and data/smoke_6.jsonl (6)")


if __name__ == "__main__":
    main()
