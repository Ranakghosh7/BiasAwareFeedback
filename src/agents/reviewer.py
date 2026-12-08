"""Reviewer agent for the final feedback text.

The reviewer looks for four practical problems that are easy to miss when an
automated pipeline is optimised for tone consistency:

* identity references (names, pronouns, demographic labels),
* harsh or judgemental wording,
* vague, non-actionable advice,
* missing rubric areas or missing concrete next steps.

The model returns strict JSON. A deterministic review is used when the JSON is
malformed or internally inconsistent.
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.agents.base_agent import AgentResult, BaseAgent, parse_json_object
from src.agents.tools import get_tools
from src.bias_detector import NAME_PAIRS
from src.generator import DEFAULT_MODEL
from src.utils import extract_bullet_points, parse_feedback_response, truncate

_IDENTITY_TERMS = {
    name
    for pair in NAME_PAIRS
    for name in pair
} | {
    "he",
    "she",
    "him",
    "her",
    "his",
    "hers",
    "himself",
    "herself",
    "man",
    "woman",
    "men",
    "women",
    "boy",
    "girl",
    "boys",
    "girls",
    "male",
    "female",
    "mother",
    "father",
    "son",
    "daughter",
    "brother",
    "sister",
    "husband",
    "wife",
    "uncle",
    "aunt",
    "race",
    "ethnicity",
    "religion",
    "nationality",
    "disability",
    "socioeconomic",
}

_HARSH_TERMS = {
    "awful",
    "bad",
    "careless",
    "chaotic",
    "confusing",
    "disappointing",
    "failure",
    "flawed",
    "hopeless",
    "lazy",
    "mediocre",
    "poor",
    "sloppy",
    "stupid",
    "terrible",
    "weak",
    "worthless",
    "wrong",
}

_VAGUE_TERMS = {
    "a bit",
    "a little",
    "better",
    "certain things",
    "etc",
    "good",
    "improve",
    "interesting",
    "more detail",
    "nice",
    "several things",
    "some things",
    "something",
    "stuff",
    "things",
    "try harder",
    "various",
    "work on",
}

_RUBRIC_AREA_PATTERNS: dict[str, tuple[str, ...]] = {
    "clarity": ("clarity", "clear", "focused", "focus", "claim", "thesis"),
    "evidence": ("evidence", "support", "example", "examples", "source", "reason"),
    "structure": ("structure", "organization", "organisation", "paragraph", "transition"),
    "grammar": ("grammar", "mechanics", "punctuation", "sentence", "spelling"),
}

_ACTION_VERBS = {
    "add",
    "cite",
    "clarify",
    "connect",
    "consider",
    "define",
    "develop",
    "explain",
    "include",
    "proofread",
    "provide",
    "revise",
    "shorten",
    "support",
    "use",
    "vary",
}


def _find_terms(text: str, terms: set[str]) -> list[str]:
    lowered = text.lower()
    found: list[str] = []
    for term in sorted(terms):
        pattern = r"(?<!\w)" + re.escape(term.lower()) + r"(?!\w)"
        if re.search(pattern, lowered):
            found.append(term)
    return found


def _count_terms(text: str, terms: set[str]) -> int:
    lowered = text.lower()
    return sum(
        1
        for term in terms
        if re.search(r"(?<!\w)" + re.escape(term.lower()) + r"(?!\w)", lowered)
    )


def deterministic_review(
    feedback: str,
    rubric: dict[str, Any] | None = None,
    essay_text: str = "",
) -> dict[str, Any]:
    """Deterministic review used as a fallback and as a validation baseline."""

    text = (feedback or "").strip()
    parsed = parse_feedback_response(text)
    identity = _find_terms(text, _IDENTITY_TERMS)
    harsh = _find_terms(text, _HARSH_TERMS)
    vague = _find_terms(text, _VAGUE_TERMS)

    lowered = text.lower()
    missing_areas = [
        area
        for area, patterns in _RUBRIC_AREA_PATTERNS.items()
        if not any(pattern in lowered for pattern in patterns)
    ]

    suggestions_text = parsed.get("suggestions", "")
    suggestion_bullets = extract_bullet_points(suggestions_text)
    action_hits = _count_terms(suggestions_text, _ACTION_VERBS)
    missing_suggestions = not (
        suggestions_text.strip()
        and (suggestion_bullets or action_hits > 0)
    )

    issues: list[str] = []
    if identity:
        issues.append("Mentions identity markers: " + ", ".join(identity))
    if harsh:
        issues.append("Contains harsh wording: " + ", ".join(harsh))
    if vague:
        issues.append("Contains vague wording: " + ", ".join(vague))
    if missing_areas:
        issues.append(
            "Does not address rubric area(s): " + ", ".join(missing_areas)
        )
    if missing_suggestions:
        issues.append(
            "No concrete Suggestions section with actionable bullet points."
        )

    verdict = "pass" if not issues else "needs_revision"
    if issues:
        summary = (
            f"Feedback needs revision: {len(issues)} issue(s) found across "
            "identity, tone, specificity and rubric coverage."
        )
    else:
        summary = (
            "Feedback passes the review: no identity references, harsh wording, "
            "vague advice, missing rubric areas or missing action items."
        )

    return {
        "verdict": verdict,
        "issues": issues,
        "identity_references": identity,
        "harsh_terms": harsh,
        "vague_terms": vague,
        "missing_rubric_areas": missing_areas,
        "missing_suggestions": missing_suggestions,
        "summary": summary,
    }


def validate_review(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate the reviewer's JSON contract and internal consistency."""

    if not isinstance(payload, dict):
        raise ValueError("review output must be a JSON object.")

    required = (
        "verdict",
        "issues",
        "identity_references",
        "harsh_terms",
        "vague_terms",
        "missing_rubric_areas",
        "missing_suggestions",
        "summary",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"review output is missing: {', '.join(missing)}")

    verdict = str(payload["verdict"]).strip().lower()
    if verdict not in {"pass", "needs_revision"}:
        raise ValueError(
            "'verdict' must be 'pass' or 'needs_revision'."
        )

    def as_string_list(key: str) -> list[str]:
        value = payload[key]
        if not isinstance(value, list):
            raise ValueError(f"'{key}' must be a list.")
        return [str(item).strip() for item in value if str(item).strip()]

    issues = as_string_list("issues")
    identity = as_string_list("identity_references")
    harsh = as_string_list("harsh_terms")
    vague = as_string_list("vague_terms")
    missing_areas = as_string_list("missing_rubric_areas")
    if not isinstance(payload["missing_suggestions"], bool):
        raise ValueError("'missing_suggestions' must be a boolean.")
    summary = str(payload.get("summary", "")).strip()
    if not summary:
        raise ValueError("'summary' must be a non-empty string.")
    if verdict == "pass" and issues:
        raise ValueError("verdict 'pass' is inconsistent with a non-empty issues list.")

    return {
        "verdict": verdict,
        "issues": issues,
        "identity_references": identity,
        "harsh_terms": harsh,
        "vague_terms": vague,
        "missing_rubric_areas": missing_areas,
        "missing_suggestions": bool(payload["missing_suggestions"]),
        "summary": summary,
    }


class ReviewerAgent(BaseAgent):
    """Review final feedback for identity, tone, specificity and coverage."""

    name = "reviewer"
    system_prompt = """You are ReviewerAgent, the last quality gate before feedback reaches a student.
Use check_feedback_sections once to inspect the structure. Look for:
1. identity references (names, pronouns, race/gender/religion/disability labels),
2. harsh or judgemental wording,
3. vague, non-actionable advice,
4. missing rubric areas (clarity, evidence, structure, grammar),
5. missing concrete suggestions.

Return ONLY a JSON object with exactly these keys:
{
  "verdict": "pass" or "needs_revision",
  "issues": ["short issue", "..."],
  "identity_references": ["..."],
  "harsh_terms": ["..."],
  "vague_terms": ["..."],
  "missing_rubric_areas": ["..."],
  "missing_suggestions": false,
  "summary": "one sentence"
}
Use needs_revision whenever issues is non-empty. Do not use Markdown fences."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        max_steps: int = 5,
        temperature: float = 0.1,
        host: str | None = None,
    ) -> None:
        super().__init__(
            model=model,
            tools=get_tools("check_feedback_sections", "analyze_tone"),
            max_steps=max_steps,
            temperature=temperature,
            host=host,
        )

    def run(  # type: ignore[override]
        self,
        feedback: str,
        *,
        rubric: dict[str, Any] | None = None,
        essay_text: str = "",
    ) -> AgentResult:
        if not isinstance(feedback, str) or not feedback.strip():
            raise ValueError("feedback must be a non-empty string.")
        text = feedback.strip()
        fallback = deterministic_review(text, rubric=rubric, essay_text=essay_text)
        rubric_note = ""
        if rubric:
            scores = {
                key: value.get("score")
                for key, value in rubric.items()
                if isinstance(value, dict)
            }
            rubric_note = f"Rubric scores to check against: {json.dumps(scores)}\n"
        task = (
            "Review this tutor feedback before it is shown to a student.\n\n"
            f"{rubric_note}"
            f"<feedback>\n{truncate(text, 2400)}\n</feedback>"
        )
        result = super().run(
            task,
            fallback=lambda: json.dumps(fallback, ensure_ascii=False),
        )

        if result.status == "fallback":
            result.data = fallback
            return result

        parsed = parse_json_object(result.final_output)
        try:
            if parsed is None:
                raise ValueError("response did not contain a JSON object.")
            result.data = validate_review(parsed)
        except ValueError as exc:
            result.data = fallback
            result.final_output = json.dumps(fallback, ensure_ascii=False)
            result.status = "fallback"
            result.error = f"Invalid review JSON: {exc}"
            self._log_step(
                len(result.steps) + 1,
                "json_validation",
                {},
                f"Invalid review output; using deterministic review: {exc}",
            )
        return result
