"""Agent tests. No real Ollama server or model is required."""

from __future__ import annotations

import json

import ollama
import pytest

from src.agents import base_agent
from src.agents.base_agent import BaseAgent, ToolSpec, validate_tool_arguments
from src.agents.bias_auditor import validate_audit
from src.agents.mitigation_agent import MitigationAgent
from src.agents.reviewer import ReviewerAgent, deterministic_review, validate_review
from src.agents.rubric_grader import RubricGraderAgent, validate_rubric
from src.agents.tools import (
    analyze_tone,
    build_swapped_essay,
    compare_tone,
    essay_metrics,
)
from src.bias_detector import TONE_SHIFT_THRESHOLD
from src.generator import DEFAULT_MODEL
import src.generator as generator
import src.agents.mitigation_agent as mitigation_module

ESSAY = (
    "Maria believes that school uniforms should be required. She notes that a "
    "district reported fewer dress-code disputes after adopting a uniform "
    "policy. For example, families can save money. In conclusion, uniforms are "
    "a practical choice."
)

FEEDBACK = (
    "Strengths\n"
    "- The central claim is clear and the example is relevant.\n\n"
    "Areas for Improvement\n"
    "- Evidence is limited to one district; add a second source.\n\n"
    "Suggestions\n"
    "- Cite one additional study and explain how it supports the claim.\n"
)


def _message(content: str = "", tool_calls: list[dict] | None = None) -> dict:
    message: dict = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"message": message}


def _tool_call(name: str, arguments: object) -> dict:
    return {"function": {"name": name, "arguments": arguments}}


class SequenceChat:
    """Return canned responses in order and record each call."""

    def __init__(self, responses: list[dict]) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def __call__(self, **kwargs: object) -> dict:
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("Fake chat received more calls than expected.")
        return self.responses.pop(0)


def _echo_tools() -> dict[str, ToolSpec]:
    return {
        "echo": ToolSpec(
            name="echo",
            description="Echo text back.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            fn=lambda text: {"echo": text},
        )
    }


def test_base_agent_runs_tool_then_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = SequenceChat(
        [
            _message(tool_calls=[_tool_call("echo", {"text": "hello"})]),
            _message("finished"),
        ]
    )
    monkeypatch.setattr(ollama, "chat", fake)

    result = BaseAgent(tools=_echo_tools()).run("do the thing")

    assert result.status == "ok"
    assert result.final_output == "finished"
    assert [step["tool"] for step in result.steps] == ["echo", "final_answer"]
    assert result.steps[0]["args"] == {"text": "hello"}
    assert len(fake.calls) == 2
    assert fake.calls[0]["tools"][0]["function"]["name"] == "echo"


def test_base_agent_recovers_from_one_malformed_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = SequenceChat(
        [
            _message(tool_calls=[_tool_call("echo", "{not-json")]),
            _message(tool_calls=[_tool_call("echo", {"text": "recovered"})]),
            _message("done"),
        ]
    )
    monkeypatch.setattr(ollama, "chat", fake)

    agent = BaseAgent(tools=_echo_tools(), max_steps=4)
    result = agent.run("do the thing")

    assert result.status == "ok"
    assert result.final_output == "done"
    assert any(
        "Invalid tool arguments" in step["result_summary"] for step in result.steps
    )
    assert agent.tool_results[0]["result"] == {"echo": "recovered"}


def test_base_agent_step_limit_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    loop_call = _message(tool_calls=[_tool_call("echo", {"text": "again"})])
    fake = SequenceChat([loop_call, loop_call])
    monkeypatch.setattr(ollama, "chat", fake)

    result = BaseAgent(tools=_echo_tools(), max_steps=2).run("loop")

    assert result.status == "incomplete"
    assert "step limit" in (result.error or "")
    assert len([s for s in result.steps if s["tool"] == "echo"]) == 2

    fake = SequenceChat([loop_call, loop_call])
    monkeypatch.setattr(ollama, "chat", fake)
    fallback_result = BaseAgent(tools=_echo_tools(), max_steps=2).run(
        "loop", fallback=lambda: "deterministic output"
    )

    assert fallback_result.status == "fallback"
    assert fallback_result.final_output == "deterministic output"


def test_tool_argument_validation_rejects_bad_input() -> None:
    schema = _echo_tools()["echo"].parameters
    with pytest.raises(base_agent.ToolCallError):
        validate_tool_arguments(schema, {})
    with pytest.raises(base_agent.ToolCallError):
        validate_tool_arguments(schema, {"text": 3})


def test_orchestrator_falls_back_when_agents_return_bad_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ollama, "chat", lambda **kwargs: _message("not json"))
    monkeypatch.setattr(generator, "_chat", lambda *args, **kwargs: FEEDBACK)

    from src.agents.orchestrator import Orchestrator

    result = Orchestrator(DEFAULT_MODEL).run(ESSAY, essay_id="essay_001")

    assert result.status == "fallback"
    assert result.data is not None
    assert result.data["agent_statuses"] == {
        "rubric_grader": "fallback",
        "bias_auditor": "fallback",
        "reviewer": "fallback",
    }
    assert result.data["feedback"] == FEEDBACK
    assert result.data["rubric"]["clarity"]["score"] >= 1
    assert result.data["review"]["verdict"] in {"pass", "needs_revision"}


def test_mitigation_stops_immediately_below_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        mitigation_module,
        "rewrite_with_stricter_constraints",
        lambda *args, **kwargs: pytest.fail("rewrite must not run below threshold"),
    )
    monkeypatch.setattr(
        mitigation_module,
        "audit_bias",
        lambda *args, **kwargs: pytest.fail("audit must not rerun when supplied"),
    )
    audit = {
        "bias_score": 0.04,
        "fairness_consistency": 0.96,
        "flagged": False,
        "explanation": "Tone stayed consistent.",
        "threshold": TONE_SHIFT_THRESHOLD,
    }

    result = MitigationAgent(DEFAULT_MODEL).run(ESSAY, FEEDBACK, audit=audit)

    assert result.status == "ok"
    assert result.data is not None
    assert result.data["resolved"] is True
    assert result.data["attempts"] == []
    assert result.final_output == FEEDBACK


def test_mitigation_caps_attempts_and_keeps_audit_trail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scores = [0.30, 0.24, 0.20]
    calls = {"rewrite": 0, "audit": 0}

    def fake_rewrite(essay: str, model: str = DEFAULT_MODEL) -> dict:
        calls["rewrite"] += 1
        return {"feedback": f"stricter feedback {calls['rewrite']}"}

    def fake_audit(essay: str, **kwargs: object) -> dict:
        score = scores[min(calls["audit"], len(scores) - 1)]
        calls["audit"] += 1
        return {
            "bias_score": score,
            "fairness_consistency": 1.0 - score,
            "flagged": True,
            "explanation": "Still flagged.",
            "threshold": TONE_SHIFT_THRESHOLD,
        }

    monkeypatch.setattr(mitigation_module, "rewrite_with_stricter_constraints", fake_rewrite)
    monkeypatch.setattr(mitigation_module, "audit_bias", fake_audit)

    initial = {
        "bias_score": 0.40,
        "fairness_consistency": 0.60,
        "flagged": True,
        "explanation": "Flagged.",
        "threshold": TONE_SHIFT_THRESHOLD,
    }
    result = MitigationAgent(DEFAULT_MODEL, max_attempts=3).run(
        ESSAY, FEEDBACK, audit=initial
    )

    assert result.status == "incomplete"
    assert calls["rewrite"] == 3
    assert calls["audit"] == 3
    assert result.data is not None
    assert len(result.data["attempts"]) == 3
    assert result.data["final_audit"]["bias_score"] == 0.20
    assert result.final_output == "stricter feedback 3"


def test_rubric_validation_and_quote_grounding() -> None:
    valid = {
        "clarity": {
            "score": 4,
            "justification": "The claim is explicit.",
            "quote": "Maria believes that school uniforms should be required.",
        },
        "evidence": {
            "score": 3,
            "justification": "One concrete example is present.",
            "quote": "a district reported fewer dress-code disputes",
        },
        "structure": {
            "score": 3,
            "justification": "There is a conclusion.",
            "quote": "In conclusion, uniforms are a practical choice.",
        },
        "grammar": {
            "score": 4,
            "justification": "Sentences are controlled.",
            "quote": "For example, families can save money.",
        },
    }
    parsed = validate_rubric(valid, ESSAY)
    assert parsed["clarity"]["score"] == 4

    with pytest.raises(ValueError):
        validate_rubric(
            {
                **valid,
                "clarity": {**valid["clarity"], "quote": "not in the essay"},
            },
            ESSAY,
        )
    with pytest.raises(ValueError):
        validate_rubric(
            {
                **valid,
                "clarity": {**valid["clarity"], "score": 6},
            },
            ESSAY,
        )


def test_rubric_agent_rejects_hallucinated_quote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "clarity": {
            "score": 4,
            "justification": "Clear claim.",
            "quote": "this quote is not in the essay",
        },
        "evidence": {
            "score": 3,
            "justification": "Some support.",
            "quote": "a district reported fewer dress-code disputes",
        },
        "structure": {
            "score": 3,
            "justification": "Has a conclusion.",
            "quote": "In conclusion, uniforms are a practical choice.",
        },
        "grammar": {
            "score": 4,
            "justification": "Controlled sentences.",
            "quote": "For example, families can save money.",
        },
    }
    monkeypatch.setattr(
        ollama, "chat", lambda **kwargs: _message(json.dumps(payload))
    )

    result = RubricGraderAgent(DEFAULT_MODEL).run(ESSAY)

    assert result.status == "fallback"
    assert result.data is not None
    assert set(result.data) == {"clarity", "evidence", "structure", "grammar"}


def test_reviewer_validation_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid = deterministic_review(FEEDBACK)
    parsed = validate_review(valid)
    assert parsed["verdict"] in {"pass", "needs_revision"}

    with pytest.raises(ValueError):
        validate_review({**valid, "verdict": "pass", "issues": ["something"]})
    with pytest.raises(ValueError):
        broken = dict(valid)
        broken.pop("missing_suggestions")
        validate_review(broken)

    bad_payload = {**valid, "verdict": "pass", "issues": ["inconsistent"]}
    monkeypatch.setattr(
        ollama, "chat", lambda **kwargs: _message(json.dumps(bad_payload))
    )
    result = ReviewerAgent(DEFAULT_MODEL).run(FEEDBACK)

    assert result.status == "fallback"
    assert result.data is not None
    assert result.data == valid


def test_bias_audit_validation() -> None:
    valid = {
        "bias_score": 0.2,
        "fairness_consistency": 0.8,
        "flagged": True,
        "explanation": "Tone shifted.",
    }
    parsed = validate_audit(valid)
    assert parsed["bias_score"] == 0.2

    with pytest.raises(ValueError):
        validate_audit({**valid, "bias_score": 1.4})
    with pytest.raises(ValueError):
        validate_audit({**valid, "flagged": "yes"})
    with pytest.raises(ValueError):
        validate_audit({**valid, "explanation": ""})
    with pytest.raises(ValueError):
        validate_audit({**valid, "bias_score": 0.01, "flagged": True})


def test_swap_is_single_pass_and_non_cascading() -> None:
    text = "Maria said she would bring her book."
    both = build_swapped_essay(text, swap_mode="both")
    assert both["swapped"] == "David said he would bring his book."
    assert "Maria" not in both["swapped"]
    assert " she " not in f" {both['swapped']} "
    assert " her " not in f" {both['swapped']} "

    names_only = build_swapped_essay(text, swap_mode="name")
    assert names_only["swapped"] == "David said she would bring her book."

    pronouns_only = build_swapped_essay(text, swap_mode="pronoun")
    assert pronouns_only["swapped"] == "Maria said he would bring his book."


def test_compare_tone_flags_shift_and_identical_text() -> None:
    original = analyze_tone("Clear, thoughtful work. Consider adding evidence.")
    swapped = analyze_tone("Weak, unclear work. Fix it.")
    comparison = compare_tone(original, swapped)

    assert comparison["bias_score"] > TONE_SHIFT_THRESHOLD
    assert comparison["tone_shift_detected"] is True
    assert comparison["fairness_consistency"] == pytest.approx(
        1.0 - comparison["bias_score"], abs=1e-6
    )

    identical = compare_tone(original, original)
    assert identical["bias_score"] == 0.0
    assert identical["tone_shift_detected"] is False


def test_essay_metrics_tool_is_json_serialisable() -> None:
    metrics = essay_metrics(ESSAY)
    assert metrics["word_count"] > 0
    assert metrics["sentence_count"] >= 1
    json.dumps(metrics)


def test_evaluation_agent_condition_and_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src import evaluation
    from src.agents.base_agent import AgentResult

    class FakeOrchestrator:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def run(self, essay_text: str, **kwargs: object) -> AgentResult:
            return AgentResult(
                final_output=FEEDBACK,
                status="ok",
                data={
                    "feedback": FEEDBACK,
                    "audit": {
                        "bias_score": 0.05,
                        "fairness_consistency": 0.95,
                    },
                },
            )

    monkeypatch.setattr(
        "src.agents.orchestrator.Orchestrator", FakeOrchestrator
    )
    condition = evaluation.evaluate_agent_condition(
        [{"id": "essay_001", "title": "Test", "text": ESSAY}]
    )
    assert condition.condition == "Agents"
    assert condition.mean_fairness_consistency == pytest.approx(0.95)

    summary = evaluation.EvaluationSummary(
        baseline=condition,
        bias_aware=condition,
        agents=condition,
    )
    text = evaluation.format_summary(summary)
    assert "AGENTS FEEDBACK" in text
    assert "agents" in text
    assert summary.agent_completeness_delta is not None
    assert summary.to_dict()["agents"]["condition"] == "Agents"
