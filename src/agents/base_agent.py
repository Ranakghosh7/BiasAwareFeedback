"""Minimal local tool-calling agent loop.

This module intentionally avoids LangChain/CrewAI. It talks to the local
Ollama server through ``ollama.chat``, validates tool arguments, logs every
tool step, and returns a structured result instead of raising on ordinary
model mistakes.

Small local models are unreliable tool callers, so callers can provide a
deterministic fallback. The fallback is used on step-limit, malformed calls,
empty responses, or unexpected agent exceptions. Ollama connection/model
errors are never swallowed.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import ollama

from src.generator import (
    DEFAULT_HOST,
    DEFAULT_MODEL,
    OllamaConnectionError,
    OllamaError,
    OllamaModelError,
)
from src.utils import truncate

ToolFunction = Callable[..., Any]
FallbackFunction = Callable[[], str]


class ToolCallError(ValueError):
    """Raised when a model tool call cannot be parsed or validated."""


@dataclass(frozen=True)
class ToolSpec:
    """A Python callable plus the JSON schema exposed to the model."""

    name: str
    description: str
    parameters: dict[str, Any]
    fn: ToolFunction

    def schema(self) -> dict[str, Any]:
        """Return an Ollama-compatible function tool schema."""

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class AgentResult:
    """Result of one agent run."""

    final_output: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    status: str = "incomplete"  # "ok" | "incomplete" | "fallback"
    model: str = DEFAULT_MODEL
    data: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_output": self.final_output,
            "steps": self.steps,
            "status": self.status,
            "model": self.model,
            "data": self.data,
            "error": self.error,
        }


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Extract and parse a JSON object from a model response.

    Handles Markdown fences and short preamble text. Returns ``None`` when no
    usable object can be parsed.
    """

    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```")
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
    candidates = [cleaned]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _message_field(message: Any, key: str, default: Any = None) -> Any:
    if isinstance(message, Mapping):
        return message.get(key, default)
    return getattr(message, key, default)


def _get_message(response: Any) -> Any:
    if isinstance(response, Mapping):
        return response.get("message", response)
    return getattr(response, "message", response)


def _extract_tool_calls(message: Any) -> list[dict[str, Any]]:
    """Normalise Ollama tool calls into simple dictionaries."""

    calls = _message_field(message, "tool_calls", None) or []
    normalised: list[dict[str, Any]] = []
    for call in calls:
        function = _message_field(call, "function", None)
        if function is None and isinstance(call, Mapping):
            function = call.get("function", {})
        name = _message_field(function, "name", "") or ""
        arguments = _message_field(function, "arguments", {})
        normalised.append(
            {
                "name": str(name),
                "arguments": arguments,
                "raw": call,
            }
        )
    return normalised


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ToolCallError(f"arguments are not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ToolCallError("arguments must be a JSON object")
        return parsed
    raise ToolCallError(f"unsupported argument type: {type(raw).__name__}")


def _type_matches(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, Mapping)
    return True


def validate_tool_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> None:
    """Validate required fields and basic JSON-schema types."""

    if "parameters" in schema and isinstance(schema["parameters"], dict):
        parameters = schema["parameters"]
    elif "properties" in schema or "required" in schema:
        # Accept a bare parameters object as well as a full function schema.
        parameters = schema
    else:
        parameters = {}
    required = parameters.get("required", [])
    properties = parameters.get("properties", {})

    missing = [key for key in required if key not in arguments]
    if missing:
        raise ToolCallError(f"missing required argument(s): {', '.join(missing)}")

    for key, value in arguments.items():
        definition = properties.get(key)
        if not definition:
            continue
        expected = definition.get("type")
        if isinstance(expected, list):
            if not any(_type_matches(value, kind) for kind in expected):
                raise ToolCallError(
                    f"argument '{key}' should be one of {expected}, got "
                    f"{type(value).__name__}"
                )
        elif isinstance(expected, str) and not _type_matches(value, expected):
            raise ToolCallError(
                f"argument '{key}' should be {expected}, got {type(value).__name__}"
            )


def _json_default(value: Any) -> str:
    try:
        return str(value)
    except Exception:  # pragma: no cover - defensive
        return "<unserialisable>"


def _summarize_result(value: Any, limit: int = 300) -> str:
    if isinstance(value, Mapping):
        keys = ", ".join(str(key) for key in list(value.keys())[:8])
        text = f"dict keys=[{keys}] " + json.dumps(
            value, ensure_ascii=False, default=_json_default
        )
    elif isinstance(value, str):
        text = value
    else:
        text = repr(value)
    return truncate(text, limit)


def _safe_arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in arguments.items():
        if isinstance(value, str):
            safe[key] = truncate(value, 220)
        elif isinstance(value, (int, float, bool)) or value is None:
            safe[key] = value
        else:
            safe[key] = truncate(json.dumps(value, ensure_ascii=False), 220)
    return safe


class BaseAgent:
    """A tiny tool-calling loop for a local Ollama model."""

    name = "base"
    system_prompt = (
        "You are a careful local assistant. Use the available tools when they "
        "help, then answer the user's request. Never invent tool results."
    )

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        tools: Mapping[str, ToolSpec] | None = None,
        max_steps: int = 6,
        temperature: float = 0.1,
        timeout_seconds: float | None = 180.0,
        host: str | None = None,
        num_predict: int = 700,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        self.model = model
        self.tools: dict[str, ToolSpec] = dict(tools or {})
        self.max_steps = max_steps
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.host = host
        self.num_predict = num_predict
        self.steps: list[dict[str, Any]] = []
        self.tool_results: list[dict[str, Any]] = []

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self.tools.values()]

    def _call_model(self, messages: list[Any]) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.num_predict,
            },
        }
        if self.tools:
            kwargs["tools"] = self.tool_schemas()

        try:
            if self.host:
                return ollama.Client(host=self.host).chat(**kwargs)
            return ollama.chat(**kwargs)
        except ollama.ResponseError as exc:
            text = str(exc)
            if "not found" in text.lower() or "pull" in text.lower():
                raise OllamaModelError(
                    f"Ollama could not load '{self.model}'. Run "
                    f"`ollama pull {self.model}` and try again. Details: {text}"
                ) from exc
            raise OllamaError(f"Ollama returned an error: {text}") from exc
        except OllamaError:
            raise
        except Exception as exc:
            raise OllamaConnectionError(
                "The agent could not reach the local Ollama server at "
                f"{self.host or DEFAULT_HOST}. Start it with `ollama serve`. "
                f"Details: {exc}"
            ) from exc

    def _log_step(
        self,
        step: int,
        tool: str,
        arguments: Mapping[str, Any],
        result_summary: str,
    ) -> None:
        self.steps.append(
            {
                "step": step,
                "tool": tool,
                "args": _safe_arguments(arguments),
                "result_summary": truncate(result_summary, 400),
            }
        )

    def _finish_failure(
        self,
        reason: str,
        step: int,
        fallback: FallbackFunction | None,
    ) -> AgentResult:
        if fallback is None:
            self._log_step(step, "incomplete", {}, reason)
            return AgentResult(
                final_output="",
                steps=self.steps,
                status="incomplete",
                model=self.model,
                error=reason,
            )

        self._log_step(step, "fallback", {}, reason)
        try:
            output = fallback()
        except OllamaError:
            raise
        except Exception as exc:
            return AgentResult(
                final_output="",
                steps=self.steps,
                status="incomplete",
                model=self.model,
                error=f"{reason}; fallback failed: {exc}",
            )

        if not isinstance(output, str):
            output = json.dumps(output, ensure_ascii=False, default=_json_default)
        return AgentResult(
            final_output=output,
            steps=self.steps,
            status="fallback",
            model=self.model,
            error=reason,
        )

    def run(
        self,
        task: str,
        *,
        fallback: FallbackFunction | None = None,
    ) -> AgentResult:
        """Run the tool loop and return a structured result.

        The model gets up to ``max_steps`` chat turns. Tool-call JSON and
        required arguments are validated. A malformed call gets one correction
        chance before the fallback/step-limit path is used.
        """

        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string.")

        self.steps = []
        self.tool_results = []
        messages: list[Any] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task},
        ]
        started = time.monotonic()
        bad_call_retries = 0
        step = 0

        for step in range(1, self.max_steps + 1):
            if (
                self.timeout_seconds is not None
                and time.monotonic() - started > self.timeout_seconds
            ):
                return self._finish_failure(
                    f"Agent timed out after {self.timeout_seconds:.0f}s.",
                    step,
                    fallback,
                )

            response = self._call_model(messages)
            message = _get_message(response)
            content = (_message_field(message, "content", "") or "").strip()
            tool_calls = _extract_tool_calls(message)

            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": content,
            }
            if tool_calls:
                assistant_message["tool_calls"] = [
                    {
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": call["arguments"],
                        },
                    }
                    for call in tool_calls
                ]
            messages.append(assistant_message)

            if not tool_calls:
                if content:
                    self._log_step(step, "final_answer", {}, content)
                    return AgentResult(
                        final_output=content,
                        steps=self.steps,
                        status="ok",
                        model=self.model,
                    )
                return self._finish_failure(
                    "Model returned neither a tool call nor a final answer.",
                    step,
                    fallback,
                )

            had_error = False
            for call in tool_calls:
                name = call["name"].strip()
                tool = self.tools.get(name)
                if tool is None:
                    bad_call_retries += 1
                    self._log_step(
                        step,
                        name or "<missing-name>",
                        {},
                        f"Unknown tool; retry {bad_call_retries}/1.",
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_name": name or "unknown",
                            "content": json.dumps(
                                {
                                    "error": f"Unknown tool '{name}'. Available: "
                                    f"{', '.join(self.tools)}"
                                }
                            ),
                        }
                    )
                    had_error = True
                    if bad_call_retries > 1:
                        return self._finish_failure(
                            f"Model repeatedly called unknown tool '{name}'.",
                            step,
                            fallback,
                        )
                    continue

                try:
                    arguments = _parse_arguments(call["arguments"])
                    validate_tool_arguments(tool.parameters, arguments)
                except ToolCallError as exc:
                    bad_call_retries += 1
                    self._log_step(
                        step,
                        name,
                        {},
                        f"Invalid tool arguments: {exc}; retry "
                        f"{bad_call_retries}/1.",
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_name": name,
                            "content": json.dumps(
                                {
                                    "error": (
                                        f"Invalid arguments for '{name}': {exc}. "
                                        "Retry once with a valid JSON object."
                                    )
                                }
                            ),
                        }
                    )
                    had_error = True
                    if bad_call_retries > 1:
                        return self._finish_failure(
                            f"Model repeatedly supplied invalid arguments for "
                            f"'{name}'.",
                            step,
                            fallback,
                        )
                    continue

                try:
                    result = tool.fn(**arguments)
                except OllamaError:
                    raise
                except Exception as exc:
                    bad_call_retries += 1
                    self._log_step(
                        step,
                        name,
                        arguments,
                        f"Tool failed: {exc}; retry {bad_call_retries}/1.",
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_name": name,
                            "content": json.dumps(
                                {"error": f"Tool '{name}' failed: {exc}"}
                            ),
                        }
                    )
                    had_error = True
                    if bad_call_retries > 1:
                        return self._finish_failure(
                            f"Tool '{name}' failed repeatedly: {exc}",
                            step,
                            fallback,
                        )
                    continue

                summary = _summarize_result(result)
                self._log_step(step, name, arguments, summary)
                self.tool_results.append(
                    {
                        "step": step,
                        "tool": name,
                        "args": arguments,
                        "result": result,
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_name": name,
                        "content": json.dumps(
                            result, ensure_ascii=False, default=_json_default
                        ),
                    }
                )

            if had_error:
                continue

        return self._finish_failure(
            f"Agent reached the step limit ({self.max_steps}) without a final "
            "answer.",
            self.max_steps,
            fallback,
        )
