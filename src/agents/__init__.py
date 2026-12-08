"""Minimal local multi-agent layer for bias-aware feedback.

The package uses only the local ``ollama`` client and a hand-written tool loop.
Importing it does not start a server or make network calls.
"""

from src.agents.base_agent import AgentResult, BaseAgent, ToolSpec
from src.agents.bias_auditor import BiasAuditorAgent, validate_audit
from src.agents.mitigation_agent import MAX_MITIGATION_ATTEMPTS, MitigationAgent
from src.agents.orchestrator import Orchestrator, format_run_summary
from src.agents.reviewer import ReviewerAgent, deterministic_review, validate_review
from src.agents.rubric_grader import (
    RUBRIC_KEYS,
    RubricGraderAgent,
    deterministic_rubric,
    validate_rubric,
)
from src.agents.tools import TOOLS, get_tools, tool_schema_json

__all__ = [
    "AgentResult",
    "BaseAgent",
    "ToolSpec",
    "TOOLS",
    "get_tools",
    "tool_schema_json",
    "RubricGraderAgent",
    "validate_rubric",
    "deterministic_rubric",
    "RUBRIC_KEYS",
    "BiasAuditorAgent",
    "validate_audit",
    "MitigationAgent",
    "MAX_MITIGATION_ATTEMPTS",
    "ReviewerAgent",
    "validate_review",
    "deterministic_review",
    "Orchestrator",
    "format_run_summary",
]
