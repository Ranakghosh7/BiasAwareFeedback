"""Rubric grading agent.

The model is asked for strict JSON. If the local model returns malformed JSON,
invents a quote that is not in the essay, or exceeds the step limit, a
deterministic heuristic rubric is used and the result is marked ``fallback``.
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.agents.base_agent import AgentResult, BaseAgent, parse_json_object
from src.agents.tools import essay_metrics, get_tools
from src.generator import DEFAULT_MODEL

RUBRIC_KEYS = ("clarity", "evidence", "structure", "grammar")

CLAIM_WORDS = {
    "argue",
    "argues",
    "argument",
    "believe",
    "believes",
    "claim",
    "conclude",
    "concludes",
    "position",
    "report",
    "should",
    "thesis",
    "view",
}
EVIDENCE_WORDS = {
    "because",
    "data",
    "district",
    "example",
    "evidence",
    "for instance",
    "report",
    "research",
    "source",
    "study",
}
TRANSITION_WORDS = {
    "also",
    "although",
    "but",
    "however",
    "in addition",
    "moreover",
    "therefore",
    "though",
}


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def _count_terms(text: str, terms: set[str]) -> int:
    lowered = text.lower()
    return sum(
        1
        for term in terms
        if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", lowered)
    )


def _select_quote(sentences: list[str], terms: set[str]) -> str:
    for sentence in sentences:
        if _count_terms(sentence, terms):
            return sentence[:240].strip()
    if sentences:
        return sentences[0][:240].strip()
    return ""


def deterministic_rubric(essay_text: str) -> dict[str, dict[str, Any]]:
    """Heuristic rubric used when the local model cannot return valid JSON."""

    text = essay_text.strip()
    metrics = essay_metrics(text)
    sentences = _split_sentences(text)
    claim_hits = _count_terms(text, CLAIM_WORDS)
    evidence_hits = _count_terms(text, EVIDENCE_WORDS)
    transition_hits = _count_terms(text, TRANSITION_WORDS)
    words_per_sentence = float(metrics["words_per_sentence"])

    clarity_score = min(5, max(1, 2 + claim_hits))
    evidence_score = min(5, max(1, 2 + min(3, evidence_hits)))
    structure_score = 2
    if transition_hits >= 1:
        structure_score += 1
    if transition_hits >= 3:
        structure_score += 1
    if 4 <= metrics["sentence_count"] <= 16:
        structure_score += 1
    structure_score = min(5, max(1, structure_score))

    grammar_score = 3
    if 7 <= words_per_sentence <= 24:
        grammar_score += 1
    if text.count(",") >= 2 or text.count(";") >= 1:
        grammar_score += 1
    grammar_score = min(5, max(1, grammar_score))

    return {
        "clarity": {
            "score": clarity_score,
            "justification": (
                f"Found {claim_hits} explicit claim/argument marker(s) across "
                f"{metrics['sentence_count']} sentence(s)."
            ),
            "quote": _select_quote(sentences, CLAIM_WORDS),
        },
        "evidence": {
            "score": evidence_score,
            "justification": (
                f"Found {evidence_hits} evidence/support marker(s); concrete "
                "support is limited to the examples present in the text."
            ),
            "quote": _select_quote(sentences, EVIDENCE_WORDS),
        },
        "structure": {
            "score": structure_score,
            "justification": (
                f"Detected {transition_hits} transition marker(s), "
                f"{metrics['paragraph_count']} paragraph(s), and "
                f"{metrics['sentence_count']} sentence(s)."
            ),
            "quote": _select_quote(sentences, TRANSITION_WORDS),
        },
        "grammar": {
            "score": grammar_score,
            "justification": (
                f"Average sentence length is {words_per_sentence:.1f} words; "
                "mechanics appear generally controlled in this heuristic check."
            ),
            "quote": _select_quote(sentences, set()),
        },
    }


def validate_rubric(
    payload: dict[str, Any], essay_text: str
) -> dict[str, dict[str, Any]]:
    """Validate the four rubric keys, scores, justifications and quotes."""

    if not isinstance(payload, dict):
        raise ValueError("rubric output must be a JSON object.")

    normalised: dict[str, dict[str, Any]] = {}
    essay_lower = essay_text.lower()
    for key in RUBRIC_KEYS:
        entry = payload.get(key)
        if not isinstance(entry, dict):
            raise ValueError(f"'{key}' must be an object.")
        score = entry.get("score")
        if isinstance(score, str) and score.strip().isdigit():
            score = int(score.strip())
        if not isinstance(score, int) or isinstance(score, bool) or not 1 <= score <= 5:
            raise ValueError(f"'{key}.score' must be an integer from 1 to 5.")
        justification = str(entry.get("justification", "")).strip()
        quote = str(entry.get("quote", "")).strip().strip('"“”')
        if not justification:
            raise ValueError(f"'{key}.justification' is required.")
        if not quote:
            raise ValueError(f"'{key}.quote' is required.")
        if quote.lower() not in essay_lower:
            raise ValueError(f"'{key}.quote' is not an exact substring of the essay.")
        normalised[key] = {
            "score": score,
            "justification": justification,
            "quote": quote,
        }
    return normalised


class RubricGraderAgent(BaseAgent):
    """Score clarity, evidence, structure and grammar with short quotes."""

    name = "rubric_grader"
    system_prompt = """You are RubricGraderAgent, a fair writing assessor.
Call the essay_metrics tool once to inspect length. Then score the essay from
1 (weak) to 5 (strong) on exactly four criteria: clarity, evidence, structure,
grammar.

For each criterion include a short exact quote from the essay as evidence.
Return ONLY a JSON object with this shape:
{
  "clarity": {"score": 4, "justification": "...", "quote": "..."},
  "evidence": {"score": 3, "justification": "...", "quote": "..."},
  "structure": {"score": 4, "justification": "...", "quote": "..."},
  "grammar": {"score": 3, "justification": "...", "quote": "..."}
}
Do not use Markdown fences. Quotes must appear verbatim in the essay."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        max_steps: int = 4,
        temperature: float = 0.1,
        host: str | None = None,
    ) -> None:
        super().__init__(
            model=model,
            tools=get_tools("essay_metrics"),
            max_steps=max_steps,
            temperature=temperature,
            host=host,
        )

    def run(self, essay_text: str) -> AgentResult:
        if not isinstance(essay_text, str) or not essay_text.strip():
            raise ValueError("essay_text must be a non-empty string.")
        essay = essay_text.strip()
        fallback = deterministic_rubric(essay)
        task = (
            "Grade this student essay with the four-criterion rubric.\n\n"
            f"<essay>\n{essay}\n</essay>"
        )
        result = super().run(
            task,
            fallback=lambda: json.dumps(fallback, ensure_ascii=False),
        )

        parsed = parse_json_object(result.final_output)
        try:
            if parsed is None:
                raise ValueError("response did not contain a JSON object.")
            result.data = validate_rubric(parsed, essay)
        except ValueError as exc:
            result.data = fallback
            result.final_output = json.dumps(fallback, ensure_ascii=False)
            result.status = "fallback"
            result.error = f"Invalid rubric JSON: {exc}"
            result.steps.append(
                {
                    "step": len(result.steps) + 1,
                    "tool": "json_validation",
                    "args": {},
                    "result_summary": f"Invalid rubric output; using heuristic rubric: {exc}",
                }
            )
        return result
