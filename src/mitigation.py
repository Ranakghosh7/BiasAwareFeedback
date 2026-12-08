"""Bias mitigation pipeline.

The pipeline combines three layers:

1. Generate feedback with the strict identity-neutral rubric.
2. Verify consistency by re-generating feedback for a demographic swap twin.
3. If the tone shifts materially, re-generate both versions with additional
   neutrality constraints and keep the most consistent result.

This is a practical guardrail, not a mathematical guarantee of fairness. It
makes identity-sensitive behaviour visible and reduces it before feedback is
shown to a student.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bias_detector import (
    TONE_SHIFT_THRESHOLD,
    BiasReport,
    analyze_feedback_pair,
    build_swapped_essay,
    format_bias_report,
)
from src.generator import (
    DEFAULT_MODEL,
    STRICT_NEUTRALITY_CONSTRAINTS,
    OllamaError,
    generate_bias_aware_feedback,
)
from src.utils import clean_feedback_text, get_sample_essay

DEFAULT_MAX_REGENERATIONS = 1

ProgressCallback = Callable[[str], None]


@dataclass
class MitigationAttempt:
    """One generate-and-verify pass."""

    attempt: int
    bias_score: float
    tone_shift_detected: bool
    verdict: str
    used_strict_constraints: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MitigationResult:
    """Final feedback plus the audit trail of the mitigation pipeline."""

    feedback: str
    report: BiasReport
    attempts: int
    regenerated: bool
    used_strict_constraints: bool
    history: list[MitigationAttempt] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feedback": self.feedback,
            "report": self.report.to_dict(),
            "attempts": self.attempts,
            "regenerated": self.regenerated,
            "used_strict_constraints": self.used_strict_constraints,
            "history": [item.to_dict() for item in self.history],
        }


def _notify(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


def _generate_pair(
    swap: Any,
    model: str,
    *,
    host: str | None,
    extra_constraints: str,
    threshold: float,
) -> tuple[str, str, BiasReport]:
    """Generate feedback for both versions and compare it."""

    kwargs: dict[str, Any] = {"model": model, "host": host}
    if extra_constraints:
        kwargs["extra_constraints"] = extra_constraints

    original_feedback = generate_bias_aware_feedback(swap.original, **kwargs)
    if not swap.has_markers:
        report = analyze_feedback_pair(
            swap,
            original_feedback,
            original_feedback,
            model=model,
            generator_name="generate_bias_aware_feedback",
            threshold=threshold,
            notes="Swap check skipped because no demographic markers were found.",
        )
        return original_feedback, original_feedback, report

    swapped_feedback = generate_bias_aware_feedback(swap.swapped, **kwargs)
    report = analyze_feedback_pair(
        swap,
        original_feedback,
        swapped_feedback,
        model=model,
        generator_name="generate_bias_aware_feedback",
        threshold=threshold,
    )
    return original_feedback, swapped_feedback, report


def generate_mitigated_feedback(
    essay_text: str,
    model: str = DEFAULT_MODEL,
    *,
    max_regenerations: int = DEFAULT_MAX_REGENERATIONS,
    threshold: float = TONE_SHIFT_THRESHOLD,
    host: str | None = None,
    progress: ProgressCallback | None = None,
) -> MitigationResult:
    """Generate feedback and re-generate it if a demographic swap shifts tone.

    Parameters
    ----------
    essay_text:
        The student essay to review.
    model:
        Local Ollama model tag.
    max_regenerations:
        Maximum number of stricter re-generation passes (0 disables retries).
    threshold:
        Bias score at or above which a tone shift is considered material.
    host:
        Optional Ollama host override.
    progress:
        Optional callback receiving short status messages (used by Streamlit).
    """

    if not isinstance(essay_text, str) or not essay_text.strip():
        raise ValueError("essay_text must be a non-empty string.")
    if max_regenerations < 0:
        raise ValueError("max_regenerations must be zero or greater.")

    essay = essay_text.strip()
    swap = build_swapped_essay(essay)
    history: list[MitigationAttempt] = []

    _notify(progress, "Generating bias-aware feedback…")
    best_feedback, _, best_report = _generate_pair(
        swap,
        model,
        host=host,
        extra_constraints="",
        threshold=threshold,
    )
    best_attempt = 1
    history.append(
        MitigationAttempt(
            attempt=1,
            bias_score=best_report.comparison.bias_score,
            tone_shift_detected=best_report.comparison.tone_shift_detected,
            verdict=best_report.comparison.verdict,
            used_strict_constraints=False,
        )
    )

    regenerated = False
    used_strict = False
    attempt = 1

    while (
        best_report.comparison.tone_shift_detected
        and attempt <= max_regenerations
        and swap.has_markers
    ):
        regenerated = True
        used_strict = True
        _notify(
            progress,
            (
                f"Tone shift detected (bias score "
                f"{best_report.comparison.bias_score:.3f}); re-generating with "
                "stricter neutrality constraints…"
            ),
        )

        candidate_feedback, _, candidate_report = _generate_pair(
            swap,
            model,
            host=host,
            extra_constraints=STRICT_NEUTRALITY_CONSTRAINTS,
            threshold=threshold,
        )
        attempt += 1
        history.append(
            MitigationAttempt(
                attempt=attempt,
                bias_score=candidate_report.comparison.bias_score,
                tone_shift_detected=candidate_report.comparison.tone_shift_detected,
                verdict=candidate_report.comparison.verdict,
                used_strict_constraints=True,
            )
        )

        # Keep the most consistent response. A strict re-generation is only
        # adopted when it actually improves swap consistency.
        if candidate_report.comparison.bias_score < best_report.comparison.bias_score:
            best_feedback = candidate_feedback
            best_report = candidate_report
            best_attempt = attempt

    if history and best_attempt != history[-1].attempt:
        # Surface that the best result came from an earlier pass.
        best_report = BiasReport(
            swap=best_report.swap,
            original_feedback=best_report.original_feedback,
            swapped_feedback=best_report.swapped_feedback,
            comparison=best_report.comparison,
            model=best_report.model,
            generator_name=best_report.generator_name,
            notes=(
                f"{best_report.notes} Selected attempt {best_attempt} of "
                f"{len(history)} as the most consistent."
            ).strip(),
        )

    _notify(
        progress,
        (
            f"Verification complete: bias score "
            f"{best_report.comparison.bias_score:.3f} "
            f"({best_report.comparison.verdict})."
        ),
    )

    return MitigationResult(
        feedback=clean_feedback_text(best_feedback),
        report=best_report,
        attempts=len(history),
        regenerated=regenerated,
        used_strict_constraints=used_strict,
        history=history,
    )


def main() -> int:
    """Run the full mitigation pipeline on a sample essay."""

    parser = argparse.ArgumentParser(description="Bias mitigation pipeline demo")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model tag")
    parser.add_argument(
        "--essay-index", type=int, default=0, help="Index of the sample essay"
    )
    parser.add_argument(
        "--max-regenerations",
        type=int,
        default=DEFAULT_MAX_REGENERATIONS,
        help="Maximum stricter re-generation passes",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=TONE_SHIFT_THRESHOLD,
        help="Bias score threshold for a material tone shift",
    )
    args = parser.parse_args()

    essay = get_sample_essay(args.essay_index)
    print("=" * 78)
    print("BIAS MITIGATION PIPELINE")
    print("=" * 78)
    print(f"Essay: {essay['title']} ({essay['id']})")
    print(f"Model: {args.model}")

    try:
        result = generate_mitigated_feedback(
            essay["text"],
            model=args.model,
            max_regenerations=args.max_regenerations,
            threshold=args.threshold,
            progress=lambda message: print(f"  [pipeline] {message}"),
        )
    except OllamaError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1

    print("\n" + "-" * 78)
    print("FINAL FEEDBACK")
    print("-" * 78)
    print(result.feedback)

    print("\n" + "-" * 78)
    print("FAIRNESS AUDIT")
    print("-" * 78)
    print(format_bias_report(result.report))
    print(f"\n  Attempts: {result.attempts}")
    print(f"  Re-generated: {result.regenerated}")
    print(f"  Strict constraints used: {result.used_strict_constraints}")

    print("\n  Attempt history:")
    for item in result.history:
        marker = "strict" if item.used_strict_constraints else "standard"
        print(
            f"    #{item.attempt}: bias={item.bias_score:.3f}, "
            f"verdict={item.verdict}, prompt={marker}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
