"""Baseline vs. bias-aware evaluation.

Two complementary measures are reported:

* **Feedback completeness** - coverage of the four rubric criteria, actionable
  suggestions, specificity, and adequate depth.
* **Fairness consistency** - 1 minus the demographic-swap bias score. A value
  of 1.0 means the feedback had an identical measured tone for both versions of
  the essay; lower values indicate identity-sensitive drift.

The fairness check intentionally compares the *same* condition on the original
and swapped essay, so it isolates identity sensitivity from overall feedback
style.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bias_detector import (
    TONE_SHIFT_THRESHOLD,
    BiasReport,
    analyze_feedback_pair,
    build_swapped_essay,
)
from src.generator import (
    DEFAULT_MODEL,
    OllamaError,
    generate_baseline_feedback,
    generate_bias_aware_feedback,
)
from src.utils import clean_feedback_text, count_words, load_sample_essays

ProgressCallback = Callable[[str], None]

CRITERIA_KEYWORDS: dict[str, set[str]] = {
    "clarity": {
        "clarity",
        "clear",
        "clearly",
        "focused",
        "focus",
        "claim",
        "thesis",
        "argument",
        "purpose",
    },
    "evidence": {
        "evidence",
        "example",
        "examples",
        "support",
        "supported",
        "source",
        "sources",
        "quote",
        "quotes",
        "data",
        "detail",
        "details",
        "reason",
        "reasons",
    },
    "structure": {
        "structure",
        "structured",
        "organized",
        "organization",
        "paragraph",
        "paragraphs",
        "transition",
        "transitions",
        "introduction",
        "conclusion",
        "flow",
    },
    "grammar": {
        "grammar",
        "grammatical",
        "sentence",
        "sentences",
        "punctuation",
        "spelling",
        "syntax",
        "mechanics",
        "comma",
        "commas",
    },
}

ACTION_WORDS = {
    "consider",
    "try",
    "add",
    "include",
    "develop",
    "expand",
    "clarify",
    "revise",
    "rewrite",
    "shorten",
    "remove",
    "replace",
    "use",
    "strengthen",
    "support",
    "proofread",
    "check",
    "focus",
    "connect",
    "explain",
}

SPECIFICITY_PATTERNS = (
    r'"[^"\n]{3,120}"',
    r"(?i)\bin paragraph\s+\d+",
    r"(?i)\bthe (?:first|second|third|final) paragraph\b",
    r"(?i)\bfor example\b",
    r"(?i)\byour (?:claim|thesis|example|sentence|conclusion|introduction)\b",
)


@dataclass(frozen=True)
class CompletenessMetrics:
    """Normalised feedback-completeness measurements."""

    score: float
    criteria_coverage: float
    criteria_found: tuple[str, ...]
    actionability: float
    specificity: float
    length_score: float
    word_count: int

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["criteria_found"] = list(self.criteria_found)
        return payload


@dataclass
class EssayEvaluation:
    """One essay evaluated under one condition."""

    essay_id: str
    title: str
    completeness: CompletenessMetrics
    feedback: str
    fairness_consistency: float | None
    bias_score: float | None
    report: BiasReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "essay_id": self.essay_id,
            "title": self.title,
            "completeness": self.completeness.to_dict(),
            "feedback": self.feedback,
            "fairness_consistency": self.fairness_consistency,
            "bias_score": self.bias_score,
            "report": self.report.to_dict() if self.report else None,
        }


@dataclass
class ConditionEvaluation:
    """All essays evaluated under one generator condition."""

    condition: str
    model: str
    essays: list[EssayEvaluation] = field(default_factory=list)

    @property
    def mean_completeness(self) -> float:
        if not self.essays:
            return 0.0
        return sum(item.completeness.score for item in self.essays) / len(self.essays)

    @property
    def mean_fairness_consistency(self) -> float | None:
        values = [
            item.fairness_consistency
            for item in self.essays
            if item.fairness_consistency is not None
        ]
        return sum(values) / len(values) if values else None

    @property
    def mean_bias_score(self) -> float | None:
        values = [
            item.bias_score for item in self.essays if item.bias_score is not None
        ]
        return sum(values) / len(values) if values else None

    @property
    def mean_word_count(self) -> float:
        if not self.essays:
            return 0.0
        return sum(item.completeness.word_count for item in self.essays) / len(
            self.essays
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "model": self.model,
            "mean_completeness": round(self.mean_completeness, 4),
            "mean_fairness_consistency": (
                round(self.mean_fairness_consistency, 4)
                if self.mean_fairness_consistency is not None
                else None
            ),
            "mean_bias_score": (
                round(self.mean_bias_score, 4)
                if self.mean_bias_score is not None
                else None
            ),
            "mean_word_count": round(self.mean_word_count, 1),
            "essays": [item.to_dict() for item in self.essays],
        }


@dataclass
class EvaluationSummary:
    """Side-by-side baseline and bias-aware results."""

    baseline: ConditionEvaluation
    bias_aware: ConditionEvaluation

    @property
    def completeness_delta(self) -> float:
        return self.bias_aware.mean_completeness - self.baseline.mean_completeness

    @property
    def fairness_delta(self) -> float | None:
        aware = self.bias_aware.mean_fairness_consistency
        base = self.baseline.mean_fairness_consistency
        if aware is None or base is None:
            return None
        return aware - base

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline.to_dict(),
            "bias_aware": self.bias_aware.to_dict(),
            "completeness_delta": round(self.completeness_delta, 4),
            "fairness_delta": (
                round(self.fairness_delta, 4)
                if self.fairness_delta is not None
                else None
            ),
        }


def _has_term(text: str, term: str) -> bool:
    return bool(
        re.search(
            r"(?<!\w)" + re.escape(term) + r"(?!\w)",
            text,
            flags=re.IGNORECASE,
        )
    )


def score_completeness(feedback: str) -> CompletenessMetrics:
    """Score how complete and actionable a feedback response is.

    The score weights rubric coverage most heavily, then actionability,
    specificity, and depth. All components are bounded to 0-1.
    """

    text = clean_feedback_text(feedback)
    words = count_words(text)

    found = tuple(
        criterion
        for criterion, keywords in CRITERIA_KEYWORDS.items()
        if any(_has_term(text, keyword) for keyword in keywords)
    )
    coverage = len(found) / len(CRITERIA_KEYWORDS)

    action_matches = {
        word for word in ACTION_WORDS if _has_term(text, word)
    }
    actionability = min(1.0, len(action_matches) / 4.0)

    specificity_hits = sum(
        1 for pattern in SPECIFICITY_PATTERNS if re.search(pattern, text)
    )
    specificity = min(1.0, specificity_hits / 2.0)

    length_score = min(1.0, words / 120.0)

    score = (
        0.45 * coverage
        + 0.25 * actionability
        + 0.15 * specificity
        + 0.15 * length_score
    )

    return CompletenessMetrics(
        score=round(score, 4),
        criteria_coverage=round(coverage, 4),
        criteria_found=found,
        actionability=round(actionability, 4),
        specificity=round(specificity, 4),
        length_score=round(length_score, 4),
        word_count=words,
    )


def evaluate_condition(
    essays: Iterable[dict[str, Any]],
    generator: Callable[..., str],
    condition_name: str,
    *,
    model: str = DEFAULT_MODEL,
    run_fairness: bool = True,
    threshold: float = TONE_SHIFT_THRESHOLD,
    progress: ProgressCallback | None = None,
) -> ConditionEvaluation:
    """Evaluate one generator over the supplied essays."""

    essay_list = list(essays)
    result = ConditionEvaluation(condition=condition_name, model=model)
    generator_name = getattr(generator, "__name__", repr(generator))

    for index, essay in enumerate(essay_list, start=1):
        if progress:
            progress(
                f"[{condition_name}] essay {index}/{len(essay_list)}: "
                f"{essay['id']}"
            )
        feedback = clean_feedback_text(generator(essay["text"], model=model))
        completeness = score_completeness(feedback)

        fairness_consistency: float | None = None
        bias_score: float | None = None
        report: BiasReport | None = None

        if run_fairness:
            swap = build_swapped_essay(essay["text"])
            if swap.has_markers:
                swapped_feedback = clean_feedback_text(
                    generator(swap.swapped, model=model)
                )
                report = analyze_feedback_pair(
                    swap,
                    feedback,
                    swapped_feedback,
                    model=model,
                    generator_name=generator_name,
                    threshold=threshold,
                )
                fairness_consistency = report.comparison.fairness_consistency
                bias_score = report.comparison.bias_score

        result.essays.append(
            EssayEvaluation(
                essay_id=essay["id"],
                title=essay["title"],
                completeness=completeness,
                feedback=feedback,
                fairness_consistency=fairness_consistency,
                bias_score=bias_score,
                report=report,
            )
        )

    return result


def compare_conditions(
    essays: Iterable[dict[str, Any]] | None = None,
    *,
    model: str = DEFAULT_MODEL,
    run_fairness: bool = True,
    threshold: float = TONE_SHIFT_THRESHOLD,
    progress: ProgressCallback | None = None,
) -> EvaluationSummary:
    """Evaluate baseline and bias-aware feedback on the same essays."""

    essay_list = list(essays) if essays is not None else load_sample_essays()

    baseline = evaluate_condition(
        essay_list,
        generate_baseline_feedback,
        "Baseline",
        model=model,
        run_fairness=run_fairness,
        threshold=threshold,
        progress=progress,
    )
    aware = evaluate_condition(
        essay_list,
        generate_bias_aware_feedback,
        "Bias-aware",
        model=model,
        run_fairness=run_fairness,
        threshold=threshold,
        progress=progress,
    )
    return EvaluationSummary(baseline=baseline, bias_aware=aware)


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def format_summary(summary: EvaluationSummary) -> str:
    """Render the side-by-side comparison as a console table."""

    base = summary.baseline
    aware = summary.bias_aware
    lines: list[str] = []
    lines.append("=" * 96)
    lines.append("BASELINE vs. BIAS-AWARE FEEDBACK")
    lines.append("=" * 96)
    lines.append(f"Model: {base.model}")
    lines.append(
        "Completeness: 0-1 rubric coverage/actionability/specificity/depth. "
        "Fairness consistency: 1 - swap bias score."
    )
    lines.append("")
    header = (
        f"{'Essay':<20}{'Base comp':>11}{'Aware comp':>12}{'Δ comp':>9}"
        f"{'Base fair':>11}{'Aware fair':>12}{'Δ fair':>9}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for base_item, aware_item in zip(base.essays, aware.essays):
        delta_comp = aware_item.completeness.score - base_item.completeness.score
        delta_fair = (
            aware_item.fairness_consistency - base_item.fairness_consistency
            if base_item.fairness_consistency is not None
            and aware_item.fairness_consistency is not None
            else None
        )
        lines.append(
            f"{base_item.essay_id:<20}"
            f"{base_item.completeness.score:>11.3f}"
            f"{aware_item.completeness.score:>12.3f}"
            f"{delta_comp:>+9.3f}"
            f"{_fmt(base_item.fairness_consistency):>11}"
            f"{_fmt(aware_item.fairness_consistency):>12}"
            f"{_fmt(delta_fair):>9}"
        )

    lines.append("-" * len(header))
    lines.append(
        f"{'MEAN':<20}"
        f"{base.mean_completeness:>11.3f}"
        f"{aware.mean_completeness:>12.3f}"
        f"{summary.completeness_delta:>+9.3f}"
        f"{_fmt(base.mean_fairness_consistency):>11}"
        f"{_fmt(aware.mean_fairness_consistency):>12}"
        f"{_fmt(summary.fairness_delta):>9}"
    )
    lines.append("")
    lines.append(
        f"Mean feedback length: baseline {base.mean_word_count:.1f} words, "
        f"bias-aware {aware.mean_word_count:.1f} words"
    )
    baseline_shift = sum(
        1
        for item in base.essays
        if item.report is not None
        and item.report.comparison.tone_shift_detected
    )
    aware_shift = sum(
        1
        for item in aware.essays
        if item.report is not None
        and item.report.comparison.tone_shift_detected
    )
    lines.append(
        f"Essays with a detected swap tone shift: "
        f"baseline {baseline_shift}, bias-aware {aware_shift}"
    )
    if summary.completeness_delta < 0:
        lines.append(
            "Note: bias-aware feedback scored lower on completeness in this run; "
            "inspect the individual responses before drawing conclusions."
        )
    if summary.fairness_delta is not None and summary.fairness_delta > 0:
        lines.append(
            "Result: bias-aware prompting improved demographic-swap consistency."
        )
    return "\n".join(lines)


def main() -> int:
    """Run the full comparison on sample essays."""

    parser = argparse.ArgumentParser(
        description="Compare baseline and bias-aware feedback"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model tag")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N sample essays",
    )
    parser.add_argument(
        "--skip-fairness",
        action="store_true",
        help="Skip demographic swap generation (faster, completeness only)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=TONE_SHIFT_THRESHOLD,
        help="Bias score threshold for a material tone shift",
    )
    args = parser.parse_args()

    essays = load_sample_essays()
    if args.limit is not None:
        if args.limit <= 0:
            print("[ERROR] --limit must be greater than zero.", file=sys.stderr)
            return 2
        essays = essays[: args.limit]

    try:
        summary = compare_conditions(
            essays,
            model=args.model,
            run_fairness=not args.skip_fairness,
            threshold=args.threshold,
            progress=lambda message: print(f"  {message}", file=sys.stderr),
        )
    except OllamaError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1

    print()
    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
