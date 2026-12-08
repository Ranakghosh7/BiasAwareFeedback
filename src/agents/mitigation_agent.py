"""Bounded mitigation agent.

The mitigation controller is deliberately deterministic: when the auditor flags
a tone shift, it regenerates feedback with stricter neutrality constraints and
re-audits, for at most three attempts. Every attempt is recorded so a reviewer
can see exactly what changed. It stops as soon as the bias score falls below the
threshold and keeps the lowest-scoring feedback seen.
"""

from __future__ import annotations

from typing import Any

from src.agents.base_agent import AgentResult, BaseAgent
from src.agents.tools import audit_bias, get_tools, rewrite_with_stricter_constraints
from src.bias_detector import TONE_SHIFT_THRESHOLD
from src.generator import DEFAULT_MODEL
from src.utils import truncate

MAX_MITIGATION_ATTEMPTS = 3


class MitigationAgent(BaseAgent):
    """Re-generate flagged feedback under stricter neutrality constraints."""

    name = "mitigation"
    system_prompt = (
        "You are MitigationAgent. When feedback is flagged for identity-sensitive "
        "tone, regenerate it with stricter neutrality constraints and re-audit."
    )

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        max_attempts: int = MAX_MITIGATION_ATTEMPTS,
        host: str | None = None,
    ) -> None:
        super().__init__(
            model=model,
            tools=get_tools("rewrite_with_stricter_constraints", "audit_bias"),
            max_steps=1,
            host=host,
        )
        self.max_attempts = max(1, min(MAX_MITIGATION_ATTEMPTS, int(max_attempts)))

    def _record(
        self,
        step: int,
        tool: str,
        args: dict[str, Any],
        summary: str,
    ) -> None:
        self._log_step(step, tool, args, summary)

    def run(  # type: ignore[override]
        self,
        essay_text: str,
        feedback: str,
        *,
        audit: dict[str, Any] | None = None,
        threshold: float = TONE_SHIFT_THRESHOLD,
        max_attempts: int | None = None,
    ) -> AgentResult:
        if not isinstance(essay_text, str) or not essay_text.strip():
            raise ValueError("essay_text must be a non-empty string.")
        if not isinstance(feedback, str) or not feedback.strip():
            raise ValueError("feedback must be a non-empty string.")

        self.steps = []
        essay = essay_text.strip()
        attempts_allowed = self.max_attempts
        if max_attempts is not None:
            attempts_allowed = max(1, min(MAX_MITIGATION_ATTEMPTS, int(max_attempts)))

        current_audit = audit or audit_bias(
            essay,
            model=self.model,
            threshold=threshold,
            feedback=feedback,
        )
        self._record(
            1,
            "audit_bias",
            {"threshold": threshold},
            (
                f"Initial bias score {current_audit['bias_score']:.3f}; "
                f"flagged={current_audit['flagged']}."
            ),
        )

        best_feedback = feedback
        best_audit = current_audit
        attempts: list[dict[str, Any]] = []

        if not current_audit.get("flagged", False):
            return AgentResult(
                final_output=best_feedback,
                steps=self.steps,
                status="ok",
                model=self.model,
                data={
                    "feedback": best_feedback,
                    "resolved": True,
                    "initial_audit": current_audit,
                    "final_audit": best_audit,
                    "attempts": attempts,
                    "attempts_allowed": attempts_allowed,
                    "threshold": threshold,
                },
            )

        step = 1
        for attempt in range(1, attempts_allowed + 1):
            rewritten = rewrite_with_stricter_constraints(essay, model=self.model)[
                "feedback"
            ]
            step += 1
            self._record(
                step,
                "rewrite_with_stricter_constraints",
                {"attempt": attempt},
                f"Attempt {attempt} produced {len(rewritten.split())} words of "
                "stricter feedback.",
            )

            attempt_audit = audit_bias(
                essay,
                model=self.model,
                threshold=threshold,
                feedback=rewritten,
            )
            step += 1
            self._record(
                step,
                "audit_bias",
                {"attempt": attempt, "threshold": threshold},
                (
                    f"Attempt {attempt} bias score "
                    f"{attempt_audit['bias_score']:.3f}; "
                    f"flagged={attempt_audit['flagged']}."
                ),
            )
            attempts.append(
                {
                    "attempt": attempt,
                    "bias_score": attempt_audit["bias_score"],
                    "fairness_consistency": attempt_audit["fairness_consistency"],
                    "flagged": attempt_audit["flagged"],
                    "explanation": attempt_audit.get("explanation", ""),
                    "feedback": rewritten,
                    "feedback_preview": truncate(rewritten, 320),
                }
            )

            if attempt_audit["bias_score"] < best_audit["bias_score"]:
                best_feedback = rewritten
                best_audit = attempt_audit

            if not attempt_audit.get("flagged", False):
                break

        resolved = not best_audit.get("flagged", False)
        return AgentResult(
            final_output=best_feedback,
            steps=self.steps,
            status="ok" if resolved else "incomplete",
            model=self.model,
            data={
                "feedback": best_feedback,
                "resolved": resolved,
                "initial_audit": current_audit,
                "final_audit": best_audit,
                "attempts": attempts,
                "attempts_allowed": attempts_allowed,
                "threshold": threshold,
            },
            error=None
            if resolved
            else (
                "Feedback still exceeds the bias threshold after "
                f"{len(attempts)} mitigation attempt(s)."
            ),
        )
