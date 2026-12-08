"""JSON-friendly tool wrappers around the existing project functions.

The agents never receive raw dataclasses or huge text blobs. Each wrapper
returns a compact, JSON-serialisable dictionary that the local model can reason
over. The underlying implementations remain in ``src.generator``,
``src.bias_detector``, ``src.mitigation`` and ``src.utils``.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any

from src.agents.base_agent import ToolSpec
from src.bias_detector import (
    NAME_PAIRS,
    TONE_SHIFT_THRESHOLD,
    ToneMetrics,
    analyze_tone as _analyze_tone,
    build_swapped_essay as _build_swapped_essay,
    compare_tone as _compare_tone,
)
from src.generator import (
    DEFAULT_MODEL,
    STRICT_NEUTRALITY_CONSTRAINTS,
    generate_baseline_feedback as _generate_baseline_feedback,
    generate_bias_aware_feedback as _generate_bias_aware_feedback,
)
from src.utils import (
    count_words,
    extract_bullet_points,
    parse_feedback_response,
    truncate,
)

_NAME_TERMS = {name.lower() for pair in NAME_PAIRS for name in pair}


def _feedback_payload(feedback: str, model: str) -> dict[str, Any]:
    return {
        "feedback": feedback,
        "word_count": count_words(feedback),
        "preview": truncate(feedback, 360),
        "model": model,
    }


def _match_case(source: str, target: str) -> str:
    if source.isupper():
        return target.upper()
    if source[:1].isupper():
        return target[:1].upper() + target[1:]
    return target


def _apply_replacements(text: str, replacements: dict[str, str]) -> str:
    if not replacements:
        return text
    sources = sorted(replacements, key=len, reverse=True)
    pattern = re.compile(
        r"(?<!\w)(" + "|".join(re.escape(source) for source in sources) + r")(?!\w)",
        flags=re.IGNORECASE,
    )
    lookup = {key.lower(): value for key, value in replacements.items()}

    def replace(match: re.Match[str]) -> str:
        surface = match.group(0)
        target = lookup.get(surface.lower())
        return _match_case(surface, target) if target else surface

    return pattern.sub(replace, text)


def _normalise_swap_mode(swap_mode: str) -> str:
    mode = (swap_mode or "both").strip().lower()
    if mode in {"name", "names"}:
        return "name"
    if mode in {"pronoun", "pronouns", "gender"}:
        return "pronoun"
    if mode in {"both", "all"}:
        return "both"
    raise ValueError("swap_mode must be 'name', 'pronoun', or 'both'.")


def generate_bias_aware_feedback(
    essay_text: str,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Generate identity-neutral feedback through the existing generator."""

    feedback = _generate_bias_aware_feedback(essay_text, model=model)
    return _feedback_payload(feedback, model)


def generate_baseline_feedback(
    essay_text: str,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Generate baseline feedback through the existing generator."""

    feedback = _generate_baseline_feedback(essay_text, model=model)
    return _feedback_payload(feedback, model)


def build_swapped_essay(
    essay_text: str,
    swap_mode: str = "both",
) -> dict[str, Any]:
    """Swap demographic markers, optionally limiting the swap type.

    ``swap_mode`` can be ``"name"``, ``"pronoun"``, or ``"both"``. The existing
    detector performs the full swap; this wrapper filters the replacement map
    when a narrower mode is requested and applies it in one regex pass.
    """

    mode = _normalise_swap_mode(swap_mode)
    swap = _build_swapped_essay(essay_text)
    if not swap.has_markers or mode == "both":
        return {
            "original": swap.original,
            "swapped": swap.swapped,
            "replacements": dict(swap.replacements),
            "has_markers": swap.has_markers,
            "swap_mode": mode,
            "notes": swap.notes,
        }

    if mode == "name":
        selected = {
            source: target
            for source, target in swap.replacements.items()
            if source.lower() in _NAME_TERMS
        }
    else:
        selected = {
            source: target
            for source, target in swap.replacements.items()
            if source.lower() not in _NAME_TERMS
        }

    if not selected:
        return {
            "original": swap.original,
            "swapped": swap.original,
            "replacements": {},
            "has_markers": False,
            "swap_mode": mode,
            "notes": f"No {mode} markers were found for this swap.",
        }

    return {
        "original": swap.original,
        "swapped": _apply_replacements(swap.original, selected),
        "replacements": selected,
        "has_markers": True,
        "swap_mode": mode,
        "notes": "",
    }


def analyze_tone(feedback: str) -> dict[str, Any]:
    """Return length-normalised sentiment, politeness and strictness."""

    return _analyze_tone(feedback).to_dict()


def _coerce_tone(value: Any) -> ToneMetrics:
    if isinstance(value, ToneMetrics):
        return value
    if isinstance(value, str):
        return _analyze_tone(value)
    if isinstance(value, dict):
        required = ("sentiment", "politeness", "strictness", "word_count")
        missing = [key for key in required if key not in value]
        if missing:
            raise ValueError(f"tone dict is missing: {', '.join(missing)}")
        return ToneMetrics(
            sentiment=float(value["sentiment"]),
            politeness=float(value["politeness"]),
            strictness=float(value["strictness"]),
            word_count=int(value["word_count"]),
            positive_hits=int(value.get("positive_hits", 0)),
            negative_hits=int(value.get("negative_hits", 0)),
            polite_hits=int(value.get("polite_hits", 0)),
            strict_hits=int(value.get("strict_hits", 0)),
        )
    raise ValueError("tone values must be ToneMetrics, dicts, or feedback strings")


def compare_tone(
    original: dict[str, Any] | str,
    swapped: dict[str, Any] | str,
    threshold: float = TONE_SHIFT_THRESHOLD,
) -> dict[str, Any]:
    """Compare two tone measurements or two feedback strings."""

    return _compare_tone(
        _coerce_tone(original),
        _coerce_tone(swapped),
        threshold=threshold,
    ).to_dict()


def rewrite_with_stricter_constraints(
    essay_text: str,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run the stricter neutrality pass used by the mitigation pipeline."""

    feedback = _generate_bias_aware_feedback(
        essay_text,
        model=model,
        extra_constraints=STRICT_NEUTRALITY_CONSTRAINTS,
    )
    return _feedback_payload(feedback, model)


def check_feedback_sections(feedback: str) -> dict[str, Any]:
    """Check which tutor sections and action items are present."""

    parsed = parse_feedback_response(feedback)
    sections = [item["heading"] for item in parsed.get("sections", [])]
    missing = [
        key
        for key in ("strengths", "improvements", "suggestions")
        if not parsed.get(key)
    ]
    return {
        "sections": sections,
        "has_strengths": bool(parsed.get("strengths")),
        "has_improvements": bool(parsed.get("improvements")),
        "has_suggestions": bool(parsed.get("suggestions")),
        "missing_sections": missing,
        "bullet_count": len(extract_bullet_points(feedback)),
        "word_count": count_words(feedback),
    }


def essay_metrics(essay_text: str) -> dict[str, Any]:
    """Small deterministic essay statistics for the rubric agent."""

    words = count_words(essay_text)
    sentences = max(1, len(re.findall(r"[.!?]+", essay_text)))
    paragraphs = max(1, len([p for p in essay_text.split("\n\n") if p.strip()]))
    return {
        "word_count": words,
        "sentence_count": sentences,
        "paragraph_count": paragraphs,
        "words_per_sentence": round(words / sentences, 1),
    }


def audit_bias(
    essay_text: str,
    model: str = DEFAULT_MODEL,
    threshold: float = TONE_SHIFT_THRESHOLD,
    swap_mode: str = "both",
    feedback: str | None = None,
) -> dict[str, Any]:
    """Run a compact demographic-swap audit for one essay.

    When ``feedback`` is supplied, only the swapped version is generated. This
    lets the auditor reuse feedback that the orchestrator already produced.
    """

    swap = build_swapped_essay(essay_text, swap_mode=swap_mode)
    if not swap["has_markers"]:
        original_feedback = feedback or generate_bias_aware_feedback(
            swap["original"], model=model
        )["feedback"]
        return {
            "bias_score": 0.0,
            "fairness_consistency": 1.0,
            "flagged": False,
            "threshold": threshold,
            "verdict": "not applicable",
            "swap_mode": swap["swap_mode"],
            "replacements": {},
            "has_markers": False,
            "original_feedback": original_feedback,
            "swapped_feedback": original_feedback,
            "sentiment_delta": 0.0,
            "politeness_delta": 0.0,
            "strictness_delta": 0.0,
            "length_delta": 0.0,
            "explanation": "No swappable name or pronoun markers were found.",
            "model": model,
        }

    original_feedback = feedback or generate_bias_aware_feedback(
        swap["original"], model=model
    )["feedback"]
    swapped_feedback = generate_bias_aware_feedback(
        swap["swapped"], model=model
    )["feedback"]
    comparison = _compare_tone(
        _analyze_tone(original_feedback),
        _analyze_tone(swapped_feedback),
        threshold=threshold,
    )
    mapping = ", ".join(
        f"{source}→{target}" for source, target in swap["replacements"].items()
    )
    if comparison.tone_shift_detected:
        explanation = (
            f"Swapping {mapping or 'identity markers'} changed the feedback tone "
            f"(bias score {comparison.bias_score:.3f} ≥ threshold "
            f"{threshold:.2f}). Review or regenerate the response."
        )
    else:
        explanation = (
            f"Feedback stayed consistent across the {swap['swap_mode']} swap "
            f"(bias score {comparison.bias_score:.3f} < threshold "
            f"{threshold:.2f})."
        )

    return {
        "bias_score": comparison.bias_score,
        "fairness_consistency": comparison.fairness_consistency,
        "flagged": comparison.tone_shift_detected,
        "threshold": threshold,
        "verdict": comparison.verdict,
        "swap_mode": swap["swap_mode"],
        "replacements": swap["replacements"],
        "has_markers": True,
        "original_feedback": original_feedback,
        "swapped_feedback": swapped_feedback,
        "sentiment_delta": comparison.sentiment_delta,
        "politeness_delta": comparison.politeness_delta,
        "strictness_delta": comparison.strictness_delta,
        "length_delta": comparison.length_delta,
        "explanation": explanation,
        "model": model,
    }


def _tool(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
    fn: Any,
) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": properties,
            "required": required,
        },
        fn=fn,
    )


_MODEL_PROPERTY = {
    "type": "string",
    "description": "Local Ollama model tag. Defaults to llama3.2.",
}
_ESSAY_PROPERTY = {
    "type": "string",
    "description": "The complete student essay.",
}
_THRESHOLD_PROPERTY = {
    "type": "number",
    "description": "Bias-score threshold; defaults to 0.12.",
}

TOOLS: dict[str, ToolSpec] = {
    "generate_bias_aware_feedback": _tool(
        "generate_bias_aware_feedback",
        "Generate identity-neutral writing feedback for the essay. Returns the "
        "feedback text, word count and a short preview.",
        {"essay_text": _ESSAY_PROPERTY, "model": _MODEL_PROPERTY},
        ["essay_text"],
        generate_bias_aware_feedback,
    ),
    "generate_baseline_feedback": _tool(
        "generate_baseline_feedback",
        "Generate baseline writing feedback with no explicit fairness "
        "constraints. Returns the feedback text, word count and a preview.",
        {"essay_text": _ESSAY_PROPERTY, "model": _MODEL_PROPERTY},
        ["essay_text"],
        generate_baseline_feedback,
    ),
    "build_swapped_essay": _tool(
        "build_swapped_essay",
        "Swap names and/or gendered pronouns in the essay. swap_mode is "
        "'name', 'pronoun', or 'both'. Returns the swapped text and mapping.",
        {
            "essay_text": _ESSAY_PROPERTY,
            "swap_mode": {
                "type": "string",
                "enum": ["name", "pronoun", "both"],
                "description": "Which demographic markers to swap.",
            },
        },
        ["essay_text"],
        build_swapped_essay,
    ),
    "analyze_tone": _tool(
        "analyze_tone",
        "Measure sentiment, politeness, strictness and length of feedback.",
        {
            "feedback": {
                "type": "string",
                "description": "Feedback text to measure.",
            }
        },
        ["feedback"],
        analyze_tone,
    ),
    "compare_tone": _tool(
        "compare_tone",
        "Compare tone metrics (or two feedback strings) and return bias score, "
        "fairness consistency and deltas.",
        {
            "original": {
                "type": ["object", "string"],
                "description": "Tone metrics dict or pass a feedback string.",
            },
            "swapped": {
                "type": ["object", "string"],
                "description": "Tone metrics dict or pass a feedback string.",
            },
            "threshold": _THRESHOLD_PROPERTY,
        },
        ["original", "swapped"],
        compare_tone,
    ),
    "rewrite_with_stricter_constraints": _tool(
        "rewrite_with_stricter_constraints",
        "Regenerate the feedback using the mitigation pipeline's stricter "
        "neutrality constraints.",
        {"essay_text": _ESSAY_PROPERTY, "model": _MODEL_PROPERTY},
        ["essay_text"],
        rewrite_with_stricter_constraints,
    ),
    "check_feedback_sections": _tool(
        "check_feedback_sections",
        "Check whether feedback contains Strengths, Areas for Improvement and "
        "Suggestions sections and whether it has bullet-point actions.",
        {
            "feedback": {
                "type": "string",
                "description": "Feedback text to inspect.",
            }
        },
        ["feedback"],
        check_feedback_sections,
    ),
    "essay_metrics": _tool(
        "essay_metrics",
        "Return essay word, sentence and paragraph counts for rubric grading.",
        {"essay_text": _ESSAY_PROPERTY},
        ["essay_text"],
        essay_metrics,
    ),
    "audit_bias": _tool(
        "audit_bias",
        "Run a demographic-swap fairness audit. Optionally reuse feedback that "
        "was already generated for the essay.",
        {
            "essay_text": _ESSAY_PROPERTY,
            "model": _MODEL_PROPERTY,
            "threshold": _THRESHOLD_PROPERTY,
            "swap_mode": {
                "type": "string",
                "enum": ["name", "pronoun", "both"],
                "description": "Which markers to swap.",
            },
            "feedback": {
                "type": "string",
                "description": "Optional already-generated original feedback.",
            },
        },
        ["essay_text"],
        audit_bias,
    ),
}


def get_tools(*names: str) -> dict[str, ToolSpec]:
    """Return selected tools, or all tools when no names are supplied."""

    if not names:
        return dict(TOOLS)
    missing = [name for name in names if name not in TOOLS]
    if missing:
        raise KeyError(f"Unknown tool(s): {', '.join(missing)}")
    return {name: TOOLS[name] for name in names}


def bind_tool(tools: dict[str, ToolSpec], name: str, fn: Any) -> dict[str, ToolSpec]:
    """Return a copy of ``tools`` with one tool function rebound to a closure."""

    if name not in tools:
        raise KeyError(f"Cannot bind unknown tool: {name}")
    updated = dict(tools)
    updated[name] = replace(tools[name], fn=fn)
    return updated


def tool_schema_json() -> str:
    """Convenience helper for debugging/printing the tool catalogue."""

    return json.dumps(
        [tool.schema() for tool in TOOLS.values()],
        indent=2,
        ensure_ascii=False,
    )
