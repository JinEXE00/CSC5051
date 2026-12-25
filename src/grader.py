"""Conservative final-answer extraction and symbolic math grading."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)


@dataclass(frozen=True)
class Extraction:
    extraction_method: str
    extracted_answer: str | None
    parse_status: str


def _balanced_group(text: str, opening: int) -> tuple[str, int] | None:
    """Return content and first index after a balanced {...} group."""
    if opening >= len(text) or text[opening] != "{":
        return None
    depth = 0
    for index in range(opening, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[opening + 1:index], index + 1
    return None


def _last_boxed(text: str) -> str | None:
    matches = list(re.finditer(r"\\boxed\s*\{", text))
    for match in reversed(matches):
        group = _balanced_group(text, match.end() - 1)
        if group is not None:
            return group[0].strip()
    return None


def _clean_explicit(text: str) -> str:
    answer = text.strip()
    if not answer:
        return ""
    boxed = _last_boxed(answer)
    if boxed is not None:
        answer = boxed
    # Answer text is expected to be short. Keep only its first nonempty line.
    answer = next((line.strip() for line in answer.splitlines() if line.strip()), "")
    # Some reflection responses append a prose correction in parentheses after
    # an otherwise complete scalar (for example, "8000 (Corrected to ...)").
    annotation = re.match(r"^(.*?)\s+\((?=[^()]*[A-Za-z])[^()]*\)\s*$", answer)
    if annotation and _TRAILING_ANSWER.fullmatch(annotation.group(1).strip()):
        answer = annotation.group(1).strip()
    return answer.rstrip(".。;； ").strip()


_TRAILING_ANSWER = re.compile(
    r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?(?:\d+(?:\.\d+)?|\.\d+))?"
    r"(?:\s*(?:\+|-|\*|/|\^|\*\*)\s*[+-]?(?:\d+(?:\.\d+)?|\.\d+))*"
    r"$|^\(\s*[+-]?[\d.]+(?:\s*,\s*[+-]?[\d.]+)+\s*\)$"
)


def extract_final_answer(response: str | None) -> Extraction:
    """Extract a final answer without guessing from arbitrary derivation text."""
    if not response or not response.strip():
        return Extraction("failed", None, "parse_failure")
    marker = "Final answer:"
    if marker in response:
        tail = response.rsplit(marker, 1)[1]
        answer = _clean_explicit(tail)
        if answer:
            return Extraction("final_answer_tag", answer, "parsed")
        return Extraction("failed", None, "parse_failure")
    boxed = _last_boxed(response)
    if boxed:
        return Extraction("boxed_fallback", boxed, "parsed")
    last_line = response.strip().splitlines()[-1].strip()
    last_line = last_line.removesuffix(".").strip()
    if _TRAILING_ANSWER.fullmatch(last_line):
        return Extraction("trailing_fallback", last_line, "parsed")
    return Extraction("failed", None, "parse_failure")


def _read_braced(text: str, start: int) -> tuple[str, int] | None:
    return _balanced_group(text, start)


def _replace_latex_fractions(text: str) -> str:
    # Repeatedly replace innermost \frac{...}{...}; supports nested fractions.
    while r"\frac" in text:
        match = re.search(r"\\(?:d?frac)\s*\{", text)
        if match is None:
            break
        numerator = _read_braced(text, match.end() - 1)
        if numerator is None:
            raise ValueError("unbalanced fraction numerator")
        denominator = _read_braced(text, numerator[1])
        if denominator is None:
            raise ValueError("unbalanced fraction denominator")
        replacement = f"(({numerator[0]})/({denominator[0]}))"
        text = text[:match.start()] + replacement + text[denominator[1]:]
    return text


def _strip_math_delimiters(text: str) -> str:
    """Remove balanced presentation wrappers around the whole answer only."""
    value = text.strip()
    changed = True
    while changed:
        changed = False
        for opening, closing in ((r"\(", r"\)"), (r"\[", r"\]"), ("$$", "$$"), ("$", "$")):
            if value.startswith(opening) and value.endswith(closing) and len(value) >= len(opening) + len(closing):
                value = value[len(opening):-len(closing)].strip()
                changed = True
                break
    return value


_UNIT_ONLY = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*"
    r"(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?|"
    r"inches?|inch|feet|foot|ft|meters?|metres?|miles?|yards?|cm|mm|km|"
    r"dollars?|bucks?|pounds?|lbs?|kilograms?|kg|grams?|g)\.?\s*$",
    re.IGNORECASE,
)


def _latex_to_sympy(answer: str) -> str:
    value = _strip_math_delimiters(answer).replace("−", "-").replace("×", "*").replace("÷", "/")
    unit_match = _UNIT_ONLY.fullmatch(value)
    if unit_match:
        value = unit_match.group(1)
    value = value.replace(r"\$", "").replace("$", "")
    # Remove thousands separators while preserving coordinate tuple commas.
    value = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", value)
    value = _replace_latex_fractions(value)
    value = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", value)
    value = re.sub(r"\\(?:left|right)\b", "", value)
    value = value.replace(r"\cdot", "*").replace(r"\times", "*")
    value = value.replace(r"\pi", "pi")
    value = re.sub(r"(?<![\w.])([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*\\?%",
                   r"((\1)/100)", value)
    value = re.sub(r"\\(?:leq|le)\b|≤", "<=", value)
    value = re.sub(r"\\(?:geq|ge)\b|≥", ">=", value)
    relation_parts = re.split(r"\s*(<=|>=)\s*", value)
    if len(relation_parts) == 5 and relation_parts[1] == relation_parts[3]:
        low, relation, middle, high = (relation_parts[0].strip(), relation_parts[1],
                                       relation_parts[2].strip(), relation_parts[4].strip())
        if low and middle and high:
            value = f"({low},{high})" if relation == "<=" else f"({high},{low})"
    value = value.replace(r"\{", "{").replace(r"\}", "}")
    value = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", value)
    value = re.sub(r"\^?\\circ|°", "", value)
    value = value.replace("^", "**")
    value = value.replace("{", "(").replace("}", ")")
    value = value.replace("[", "(").replace("]", ")")
    value = re.sub(r"\bi\b", "I", value)
    value = re.sub(r"(?<![\w.])0+(\d+)(?![\w.])", r"\1", value)
    if re.search(r"[^\w\s.+*/(),-]", value):
        raise ValueError("unsupported math syntax")
    return value


def parse_math_answer(answer: str | None) -> Any | None:
    """Parse supported numeric and common LaTeX expressions; return None if unsupported."""
    if answer is None or not answer.strip():
        return None
    try:
        expression = _latex_to_sympy(answer)
        return parse_expr(
            expression,
            local_dict={"pi": sp.pi, "sqrt": sp.sqrt, "I": sp.I},
            transformations=standard_transformations + (implicit_multiplication_application,),
        )
    except (SyntaxError, TypeError, ValueError, ZeroDivisionError, sp.SympifyError):
        return None


def equivalent_answers(predicted: str | None, reference: str | None) -> bool | None:
    """Return True/False, or None when either answer cannot be graded reliably."""
    left, right = parse_math_answer(predicted), parse_math_answer(reference)
    if left is None or right is None:
        return None
    try:
        if isinstance(left, (tuple, list)) or isinstance(right, (tuple, list)):
            return left == right
        result = sp.simplify(left - right)
        return bool(result == 0 or result.equals(0))
    except (TypeError, ValueError, AttributeError):
        return None


def grade_response(response: str | None, reference_answer: str) -> dict[str, Any]:
    extraction = extract_final_answer(response)
    correct = equivalent_answers(extraction.extracted_answer, reference_answer)
    return {
        "raw_response": response,
        **asdict(extraction),
        "is_correct": correct is True,
        "gradable": correct is not None,
        "grading_status": "graded" if correct is not None else "ungradable",
    }
