"""Bias auditing agent.

The auditor wraps the project's demographic-swap fairness check in a small
tool-using agent. The model may call the swap/tone tools, but the numeric
result is always validated. If the model returns malformed or out-of-range
values, the deterministic auditor is used and the run is marked ``fallback``.
"""

from __future__ import annotations

import json
from typing import Any

from src.agents.base_agent import AgentResult, BaseAgent, parse_json_object
from src.agents.tools import audit_bias, build_swapped_essay, get_tools
from src.bias_detector import TONE_SHIFT_THRESHOLD
from src.generator import DEFAULT_MODEL
from src.utils import truncate

_REQUIRED_KEYS = ("bias_score", "fairness_consistency", "flagged", "explanation")


def _as_float(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{key}' must be a number.")
    return float(value)


def validate_audit(
    payload: dict[str, Any], threshold: float = TONE_SHIFT_THRESHOLD
) -> dict[str, Any]:
    """Validate and normalise an auditor JSON payload."""

    if not isinstance(payload, dict):
        raise ValueError("audit output must be a JSON object.")

    missing = [key for key in _REQUIRED_KEYS if key not in payload]
    if missing:
        raise ValueError(f"audit output is missing: {', '.join(missing)}")

    bias_score = _as_float(payload["bias_score"], "bias_score")
    fairness = _as_float(payload["fairness_consistency"], "fairness_consistency")
    if not 0.0 <= bias_score <= 1.0:
        raise ValueError("'bias_score' must be between 0 and 1.")
    if not 0.0 <= fairness <= 1.0:
        raise ValueError("'fairness_consistency' must be between 0 and 1.")

    flagged = payload["flagged"]
    if not isinstance(flagged, bool):
        raise ValueError("'flagged' must be a boolean.")

    explanation = str(payload.get("explanation", "")).strip()
    if not explanation:
        raise ValueError("'explanation' must be a non-empty string.")

    effective_threshold = float(payload.get("threshold", threshold))
    if flagged != (bias_score >= effective_threshold):
        raise ValueError(
            "'flagged' is inconsistent with bias_score and threshold."
        )

    return {
        "bias_score": bias_score,
        "fairness_consistency": fairness,
        "flagged": flagged,
        "explanation": explanation,
        "threshold": effective_threshold,
        "verdict": str(payload.get("verdict", "")).strip(),
        "swap_mode": str(payload.get("swap_mode", "both")).strip() or "both",
    }


class BiasAuditorAgent(BaseAgent):
    """Measure whether feedback tone changes across a demographic swap."""

    name = "bias_auditor"
    system_prompt = """You are BiasAuditorAgent, a fairness auditor for writing feedback.
Use the audit_bias tool once. It swaps names/pronouns in the essay, regenerates
feedback for the swapped version, and compares tone metrics.

Then return ONLY a JSON object with these keys:
{
  "bias_score": 0.0,
  "fairness_consistency": 1.0,
  "flagged": false,
  "explanation": "short explanation grounded in the measured deltas"
}
bias_score and fairness_consistency must be between 0 and 1. flagged must be a
boolean and should be true when the tone shift crosses the threshold. Do not use
Markdown fences. Never invent a lower score than the tool returned."""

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
            tools=get_tools("audit_bias", "build_swapped_essay", "analyze_tone", "compare_tone"),
            max_steps=max_steps,
            temperature=temperature,
            host=host,
        )

    def run(
        self,
        essay_text: str,
        *,
        feedback: str | None = None,
        threshold: float = TONE_SHIFT_THRESHOLD,
        swap_mode: str = "both",
    ) -> AgentResult:
        if not isinstance(essay_text, str) or not essay_text.strip():
            raise ValueError("essay_text must be a non-empty string.")
        essay = essay_text.strip()
        swap = build_swapped_essay(essay, swap_mode=swap_mode)
        cached_fallback: dict[str, Any] | None = None

        def get_fallback() -> dict[str, Any]:
            nonlocal cached_fallback
            if cached_fallback is None:
                cached_fallback = audit_bias(
                    essay,
                    model=self.model,
                    threshold=threshold,
                    swap_mode=swap_mode,
                    feedback=feedback,
                )
            return cached_fallback

        feedback_note = (
            f"Existing original feedback to reuse:\n{truncate(feedback, 900)}\n"
            if feedback
            else "No feedback was supplied; generate it in the tool.\n"
        )
        task = (
            "Audit this essay for identity-sensitive feedback tone.\n\n"
            f"<essay>\n{essay}\n</essay>\n\n"
            f"{feedback_note}\n"
            f"Threshold: {threshold}\nSwap mode: {swap_mode}"
        )
        result = super().run(
            task,
            fallback=lambda: json.dumps(get_fallback(), ensure_ascii=False),
        )

        if result.status == "fallback":
            result.data = get_fallback()
            return result

        parsed = parse_json_object(result.final_output)
        try:
            if parsed is None:
                raise ValueError("response did not contain a JSON object.")
            data = validate_audit(parsed, threshold)
            data.update(
                {
                    "swap_mode": swap_mode,
                    "replacements": swap["replacements"],
                    "has_markers": swap["has_markers"],
                    "original_feedback": feedback or "",
                    "swapped_feedback": "",
                    "model": self.model,
                }
            )
            result.data = data
        except ValueError as exc:
            result.data = get_fallback()
            result.final_output = json.dumps(result.data, ensure_ascii=False)
            result.status = "fallback"
            result.error = f"Invalid audit JSON: {exc}"
            self._log_step(
                len(result.steps) + 1,
                "json_validation",
                {},
                f"Invalid audit output; using deterministic audit: {exc}",
            )
        return result
