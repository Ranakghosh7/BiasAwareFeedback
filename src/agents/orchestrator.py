"""Multi-agent orchestration for bias-aware feedback.

Flow::

    RubricGraderAgent -> feedback generation -> BiasAuditorAgent
        -> MitigationAgent (only when flagged) -> ReviewerAgent

Every agent has a deterministic fallback, so a malformed model response does not
crash the pipeline. Ollama connection/model errors are not hidden: they are
raised so the caller can tell the user to start the local server or pull the
model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.agents.base_agent import AgentResult
from src.agents.bias_auditor import BiasAuditorAgent
from src.agents.mitigation_agent import MAX_MITIGATION_ATTEMPTS, MitigationAgent
from src.agents.reviewer import ReviewerAgent
from src.agents.rubric_grader import RubricGraderAgent, deterministic_rubric
from src.agents.tools import audit_bias, generate_bias_aware_feedback
from src.bias_detector import TONE_SHIFT_THRESHOLD
from src.generator import (
    DEFAULT_MODEL,
    OllamaConnectionError,
    OllamaModelError,
    check_ollama_available,
)
from src.utils import count_words, load_sample_essays

ProgressCallback = Callable[[str], None]


def _notify(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


class Orchestrator:
    """Coordinate the rubric, audit, mitigation and review agents."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        threshold: float = TONE_SHIFT_THRESHOLD,
        max_mitigation_attempts: int = MAX_MITIGATION_ATTEMPTS,
        host: str | None = None,
    ) -> None:
        self.model = model
        self.threshold = threshold
        self.max_mitigation_attempts = max(
            1, min(MAX_MITIGATION_ATTEMPTS, int(max_mitigation_attempts))
        )
        self.host = host

    def run(
        self,
        essay_text: str,
        *,
        essay_id: str = "",
        title: str = "",
        progress: ProgressCallback | None = None,
    ) -> AgentResult:
        if not isinstance(essay_text, str) or not essay_text.strip():
            raise ValueError("essay_text must be a non-empty string.")
        essay = essay_text.strip()

        _notify(progress, "RubricGraderAgent: scoring the essay")
        rubric_result = RubricGraderAgent(
            self.model, host=self.host
        ).run(essay)
        rubric_data = rubric_result.data or deterministic_rubric(essay)

        _notify(progress, "Generating identity-neutral feedback")
        feedback_payload = generate_bias_aware_feedback(essay, model=self.model)
        initial_feedback = feedback_payload["feedback"]

        _notify(progress, "BiasAuditorAgent: running demographic swap audit")
        auditor = BiasAuditorAgent(self.model, host=self.host)
        audit_result = auditor.run(
            essay,
            feedback=initial_feedback,
            threshold=self.threshold,
        )
        audit_data = audit_result.data or audit_bias(
            essay,
            model=self.model,
            threshold=self.threshold,
            feedback=initial_feedback,
        )

        final_feedback = initial_feedback
        final_audit = audit_data
        mitigation_data: dict[str, Any] | None = None
        mitigation_result: AgentResult | None = None

        if audit_data.get("flagged", False):
            _notify(
                progress,
                "MitigationAgent: feedback flagged, regenerating with stricter "
                "constraints",
            )
            mitigation_result = MitigationAgent(
                self.model,
                max_attempts=self.max_mitigation_attempts,
                host=self.host,
            ).run(
                essay,
                initial_feedback,
                audit=audit_data,
                threshold=self.threshold,
                max_attempts=self.max_mitigation_attempts,
            )
            mitigation_data = mitigation_result.data
            if mitigation_data:
                final_feedback = mitigation_data.get("feedback", final_feedback)
                final_audit = mitigation_data.get("final_audit", final_audit)

        _notify(progress, "ReviewerAgent: checking final feedback")
        reviewer = ReviewerAgent(self.model, host=self.host)
        review_result = reviewer.run(
            final_feedback,
            rubric=rubric_data,
            essay_text=essay,
        )

        agent_results = {
            "rubric_grader": rubric_result,
            "bias_auditor": audit_result,
            "reviewer": review_result,
        }
        if mitigation_result is not None:
            agent_results["mitigation"] = mitigation_result

        statuses = [result.status for result in agent_results.values()]
        if "incomplete" in statuses:
            status = "incomplete"
        elif "fallback" in statuses:
            status = "fallback"
        else:
            status = "ok"

        errors = [
            f"{name}: {result.error}"
            for name, result in agent_results.items()
            if result.error
        ]

        steps: list[dict[str, Any]] = []
        for name, result in agent_results.items():
            for step in result.steps:
                steps.append({"agent": name, **step})

        data = {
            "essay_id": essay_id,
            "title": title,
            "model": self.model,
            "threshold": self.threshold,
            "word_count": count_words(essay),
            "rubric": rubric_data,
            "feedback": final_feedback,
            "initial_feedback": initial_feedback,
            "audit": final_audit,
            "initial_audit": audit_data,
            "mitigation": mitigation_data,
            "review": review_result.data,
            "agent_statuses": {
                name: result.status for name, result in agent_results.items()
            },
        }

        return AgentResult(
            final_output=final_feedback,
            steps=steps,
            status=status,
            model=self.model,
            data=data,
            error="; ".join(errors) if errors else None,
        )


def format_run_summary(result: AgentResult) -> str:
    """Render one orchestrator result as readable console text."""

    data = result.data or {}
    rubric = data.get("rubric", {})
    audit = data.get("audit", {})
    review = data.get("review", {})
    mitigation = data.get("mitigation") or {}
    agent_statuses = data.get("agent_statuses", {})

    lines = [
        f"Essay: {data.get('essay_id') or '(untitled)'} - {data.get('title') or ''}".rstrip(),
        f"Model: {result.model} | Status: {result.status}",
    ]
    if rubric:
        scores = ", ".join(
            f"{key} {value.get('score')}/5"
            for key, value in rubric.items()
            if isinstance(value, dict)
        )
        lines.append(f"Rubric: {scores}")
    if audit:
        lines.append(
            "Bias audit: "
            f"score={audit.get('bias_score', 0.0):.3f}, "
            f"fairness={audit.get('fairness_consistency', 1.0):.3f}, "
            f"flagged={audit.get('flagged', False)}"
        )
    if mitigation:
        lines.append(
            "Mitigation: "
            f"{len(mitigation.get('attempts', []))} attempt(s), "
            f"resolved={mitigation.get('resolved', False)}"
        )
    if review:
        lines.append(
            f"Review: {review.get('verdict', 'unknown')} - "
            f"{review.get('summary', '')}"
        )
    if agent_statuses:
        lines.append(
            "Agent statuses: "
            + ", ".join(f"{name}={status}" for name, status in agent_statuses.items())
        )
    if result.error:
        lines.append(f"Notes: {result.error}")
    lines.append("Final feedback:")
    lines.append(result.final_output)
    return "\n".join(lines)


def _select_essays(
    essays: list[dict[str, Any]], essay_id: str | None, limit: int
) -> list[dict[str, Any]]:
    if essay_id:
        selected = [essay for essay in essays if essay.get("id") == essay_id]
        if not selected:
            raise SystemExit(f"No sample essay with id '{essay_id}'.")
        return selected
    return essays[: max(0, limit)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the local multi-agent bias-aware feedback pipeline."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Number of sample essays to process (default: 1).",
    )
    parser.add_argument(
        "--essay-id",
        default=None,
        help="Process one sample essay by id, ignoring --limit.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Local Ollama model.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=TONE_SHIFT_THRESHOLD,
        help="Bias-score threshold for mitigation (default: 0.12).",
    )
    parser.add_argument(
        "--max-mitigation-attempts",
        type=int,
        default=MAX_MITIGATION_ATTEMPTS,
        help="Maximum stricter-feedback attempts (1-3, default: 3).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON instead of readable summaries.",
    )
    args = parser.parse_args(argv)

    try:
        check_ollama_available(args.model)
    except OllamaConnectionError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    except OllamaModelError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 3

    essays = _select_essays(load_sample_essays(), args.essay_id, args.limit)
    orchestrator = Orchestrator(
        args.model,
        threshold=args.threshold,
        max_mitigation_attempts=args.max_mitigation_attempts,
    )

    results: list[AgentResult] = []
    for essay in essays:
        print(
            f"\n=== Running agent pipeline for {essay['id']} ===",
            file=sys.stderr,
        )
        result = orchestrator.run(
            essay["text"],
            essay_id=essay["id"],
            title=essay["title"],
            progress=lambda message: print(f"  {message}", file=sys.stderr),
        )
        results.append(result)
        if not args.json:
            print()
            print(format_run_summary(result))

    if args.json:
        print(
            json.dumps(
                [result.to_dict() for result in results],
                indent=2,
                ensure_ascii=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
