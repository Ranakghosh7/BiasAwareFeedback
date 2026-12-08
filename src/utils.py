"""Shared helpers for loading sample essays and parsing model responses.

This module intentionally has no dependency on Ollama so that data can be
inspected and tested without a running model server.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLE_PATH = PROJECT_ROOT / "data" / "raw_samples" / "sample_essays.json"

REQUIRED_ESSAY_FIELDS = ("id", "title", "topic", "style", "text")

# Headings a tutor model commonly returns. Matching is case-insensitive and
# tolerant of Markdown decorations and trailing colons.
_HEADING_RE = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?[ \t]*"
    r"(strengths?|what works well|positive aspects|"
    r"areas? (?:for|of) improvement|weaknesses?|"
    r"suggestions?|recommendations?|next steps?|"
    r"overall(?: feedback)?)[ \t]*(?:\*\*)?[ \t]*:?[ \t]*"
)

_HEADING_KEYS = {
    "strength": "strengths",
    "strengths": "strengths",
    "what works well": "strengths",
    "positive aspects": "strengths",
    "area for improvement": "improvements",
    "areas for improvement": "improvements",
    "area of improvement": "improvements",
    "areas of improvement": "improvements",
    "weakness": "improvements",
    "weaknesses": "improvements",
    "suggestion": "suggestions",
    "suggestions": "suggestions",
    "recommendation": "suggestions",
    "recommendations": "suggestions",
    "next step": "suggestions",
    "next steps": "suggestions",
    "overall": "summary",
    "overall feedback": "summary",
}

_BULLET_RE = re.compile(r"(?m)^[ \t]*(?:[-*•]|\d+[.)])[ \t]+(.+)$")


def load_sample_essays(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load and validate the sample essay dataset.

    Parameters
    ----------
    path:
        Optional path to a JSON file. It may contain either a list of essays
        or an object with an ``essays`` list.

    Returns
    -------
    list[dict[str, Any]]
        Validated essay records. Each record contains ``id``, ``title``,
        ``topic``, ``style`` and ``text``.
    """

    sample_path = Path(path) if path is not None else DEFAULT_SAMPLE_PATH
    if not sample_path.exists():
        raise FileNotFoundError(
            f"Sample essay file not found: {sample_path}. "
            "Expected data/raw_samples/sample_essays.json in the project root."
        )

    try:
        with sample_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {sample_path}: {exc}") from exc

    if isinstance(payload, dict):
        payload = payload.get("essays", [])

    if not isinstance(payload, list) or not payload:
        raise ValueError(f"{sample_path} must contain a non-empty list of essays.")

    essays: list[dict[str, Any]] = []
    for index, entry in enumerate(payload):
        if not isinstance(entry, dict):
            raise ValueError(f"Essay at index {index} must be a JSON object.")
        missing = [field for field in REQUIRED_ESSAY_FIELDS if field not in entry]
        if missing:
            raise ValueError(
                f"Essay at index {index} is missing required field(s): "
                f"{', '.join(missing)}"
            )
        text = str(entry["text"]).strip()
        if not text:
            raise ValueError(f"Essay at index {index} has empty text.")
        record = {field: entry[field] for field in REQUIRED_ESSAY_FIELDS}
        record["text"] = text
        essays.append(record)

    return essays


def load_essay_texts(path: str | Path | None = None) -> list[str]:
    """Return only the essay texts from the sample dataset."""

    return [essay["text"] for essay in load_sample_essays(path)]


def get_sample_essay(index: int = 0, path: str | Path | None = None) -> dict[str, Any]:
    """Return a single sample essay by index, with a helpful range error."""

    essays = load_sample_essays(path)
    if index < 0 or index >= len(essays):
        raise IndexError(
            f"Essay index {index} is out of range; dataset has {len(essays)} essays."
        )
    return essays[index]


def count_words(text: str) -> int:
    """Count whitespace-delimited words, ignoring empty strings."""

    return len(re.findall(r"\b[\w'-]+\b", text))


def clean_feedback_text(text: str) -> str:
    """Normalise a raw model response into readable plain text.

    The model is asked for plain text, but local models sometimes wrap the
    whole answer in a Markdown code fence or add extra blank lines. This
    helper removes the fence and collapses excessive blank space without
    destroying paragraph/section boundaries.
    """

    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _normalise_heading(raw_heading: str) -> str:
    key = re.sub(r"\s+", " ", raw_heading.strip().lower())
    return _HEADING_KEYS.get(key, "other")


def parse_feedback_response(text: str) -> dict[str, Any]:
    """Split a free-form tutor response into labelled sections.

    Returns a dictionary with ``strengths``, ``improvements``, ``suggestions``,
    ``summary`` and ``other`` strings plus a ``sections`` list preserving the
    original heading order. When the model ignores the requested format, the
    full cleaned response is placed in ``other`` so callers never lose text.
    """

    cleaned = clean_feedback_text(text)
    result: dict[str, Any] = {
        "strengths": "",
        "improvements": "",
        "suggestions": "",
        "summary": "",
        "other": "",
        "sections": [],
    }
    if not cleaned:
        return result

    matches = list(_HEADING_RE.finditer(cleaned))
    if not matches:
        result["other"] = cleaned
        return result

    for index, match in enumerate(matches):
        key = _normalise_heading(match.group(1))
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(cleaned)
        content = cleaned[start:end].strip()
        if not content:
            continue
        result["sections"].append({"heading": key, "content": content})
        if key in ("strengths", "improvements", "suggestions", "summary"):
            result[key] = (
                f"{result[key]}\n\n{content}".strip() if result[key] else content
            )
        else:
            result["other"] = (
                f"{result['other']}\n\n{content}".strip()
                if result["other"]
                else content
            )

    if not result["sections"]:
        result["other"] = cleaned
    return result


def extract_bullet_points(text: str) -> list[str]:
    """Extract bullet or numbered list items from a response."""

    return [match.group(1).strip() for match in _BULLET_RE.finditer(text or "")]


def first_nonempty(*values: str) -> str:
    """Return the first non-empty string from ``values`` or an empty string."""

    for value in values:
        if value and value.strip():
            return value.strip()
    return ""


def truncate(text: str, limit: int = 600) -> str:
    """Shorten text for compact console or UI display."""

    cleaned = clean_feedback_text(text)
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 1)].rstrip() + "…"


def format_essay_record(essay: dict[str, Any], max_chars: int | None = None) -> str:
    """Format an essay record as a short console-friendly header plus text."""

    text = essay["text"] if max_chars is None else truncate(essay["text"], max_chars)
    return (
        f"[{essay['id']}] {essay['title']} "
        f"({essay['style']}; topic: {essay['topic']})\n{text}"
    )


def iter_essays(path: str | Path | None = None) -> Iterable[dict[str, Any]]:
    """Iterate over validated sample essays."""

    yield from load_sample_essays(path)
