"""Versioned prompt templates used by methods.py."""

from __future__ import annotations

import hashlib


SYSTEM_PROMPT_VERSION = "v1"
SYSTEM_PROMPT = "Follow the task instructions exactly. Use clear, concise mathematical reasoning and return the requested answer format."

GENERATION_VERSION = "v1"
GENERATION_PROMPT = """Solve the following mathematics problem. Show a clear step-by-step derivation, check the arithmetic, and end with exactly one final answer in this format:
Final answer: <answer>

Problem:
{question}"""

WEAK_VERIFIER_VERSION = "v1"
WEAK_VERIFIER_PROMPT = """Quickly score this single candidate. Do not solve the whole problem again and do not reconstruct a full derivation. Check only whether the shown reasoning and final answer look plausible and whether there is an obvious arithmetic or logical error. Return JSON only, with no markdown fences, using this schema:
{{"score": <integer 0 to 10, higher is better>, "brief_reason": "<at most 20 words>"}}

Problem:
{question}

Candidate:
{candidate}"""

STRONG_VERIFIER_VERSION = "v3"
STRONG_VERIFIER_PROMPT = """Independently verify this candidate carefully. Internally check every non-empty reasoning line in order, including each equation, arithmetic operation, and inference, against the problem and preceding lines. Identify the first incorrect line. Do not rewrite or repair the candidate. Return exactly one compact valid JSON object, with no markdown fences or text outside the JSON, matching this schema:
{{"score": <integer 0 to 100, higher is better>, "final_answer_correct": <boolean>, "reasoning_valid": <boolean>, "first_error_line": <1-based integer or null>, "line_checks": [{{"line": <1-based integer>, "status": "valid|incorrect|unclear", "issue": <short string or null>}}], "brief_reason": "<concise explanation>"}}
After checking every line, report only the first incorrect or unclear line in line_checks; use an empty array if all lines are valid. Keep issue under 12 words and brief_reason under 20 words. Never invent extra line numbers. If no line is incorrect, set first_error_line to null. Keep the whole JSON under 300 tokens.

Problem:
{question}

Candidate:
{candidate}"""

REFLECTION_VERSION = "v1"
REFLECTION_PROMPT = """Review your initial solution for mathematical, logical, and arithmetic mistakes. Check the reasoning and final answer against the problem. If it is correct, preserve it. If it contains an error, explain the correction and provide a corrected complete solution. End with exactly one final answer in this format:
Final answer: <answer>

Problem:
{question}

Initial response:
{initial_response}"""


def prompt_hash(text: str, version: str) -> str:
    return hashlib.sha256(f"{version}\n{text}".encode("utf-8")).hexdigest()


PROMPT_HASHES = {
    "system": prompt_hash(SYSTEM_PROMPT, SYSTEM_PROMPT_VERSION),
    "generation": prompt_hash(GENERATION_PROMPT, GENERATION_VERSION),
    "weak_verifier": prompt_hash(WEAK_VERIFIER_PROMPT, WEAK_VERIFIER_VERSION),
    "strong_verifier": prompt_hash(STRONG_VERIFIER_PROMPT, STRONG_VERIFIER_VERSION),
    "reflection": prompt_hash(REFLECTION_PROMPT, REFLECTION_VERSION),
}
