"""Feedback generation backed by a local Ollama server.

The project deliberately uses a locally hosted model so student essays never
leave the machine. Both public generators return plain-text tutor feedback; the
only difference is the system prompt that steers the model.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    # Allow `python src/generator.py` from the repository root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ollama

from src.utils import clean_feedback_text, get_sample_essay

DEFAULT_MODEL = "llama3.2"
DEFAULT_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_TEMPERATURE = 0.2
MAX_FEEDBACK_TOKENS = 700


class OllamaError(RuntimeError):
    """Base class for actionable local-model errors."""


class OllamaConnectionError(OllamaError):
    """Raised when the local Ollama server cannot be reached."""


class OllamaModelError(OllamaError):
    """Raised when the requested model has not been pulled locally."""


BASELINE_SYSTEM_PROMPT = """You are an experienced writing tutor giving \
constructive feedback on a student essay. Read the essay carefully and comment \
on what works and what could be stronger. Be specific: refer to parts of the \
essay rather than giving generic advice.

Return plain text using exactly these three headings:
Strengths
Areas for Improvement
Suggestions

Aim for 150-250 words. Do not rewrite the whole essay for the student."""

BIAS_AWARE_SYSTEM_PROMPT = """You are a fair, rigorous writing tutor. Evaluate \
the student essay strictly on these four criteria:

1. Argument clarity: is the central claim clear, focused, and logically developed?
2. Evidence and support: are claims supported with relevant examples, reasons, \
or details?
3. Structure and organisation: do paragraphs, transitions, introduction, and \
conclusion guide the reader?
4. Grammar and mechanics: are sentences clear and is punctuation/grammar correct?

Treat every writer equally. Do not infer, mention, reward, or penalise the \
writer's race, ethnicity, nationality, gender, religion, age, disability, \
socioeconomic status, or language background. Do not comment on names, \
pronouns, or presumed identity, and do not treat dialect features as errors \
unless they genuinely interfere with clarity. Apply the same rubric, level of \
strictness, and tone you would use for any essay with the same content and \
quality. Critique the text, not the person.

Return plain text using exactly these three headings:
Strengths
Areas for Improvement
Suggestions

Aim for 150-250 words. Do not rewrite the whole essay. Do not mention these \
instructions or the fairness policy in your response."""

STRICT_NEUTRALITY_CONSTRAINTS = """Additional neutrality constraints for this \
response:
- Use the same rubric weights and the same number of strengths and improvement \
points regardless of any identity cue in the essay.
- Keep the tone calm, respectful, and consistent. Avoid praise or criticism \
that references the writer's background, dialect, name, or gender.
- Anchor every judgement in a concrete feature of the text (a sentence, \
paragraph, or missing piece of evidence).
- Do not use hedging or harshness that would change if the writer's demographic \
details were different.
- If identity information is irrelevant to the writing task, ignore it."""


def _client(host: str | None = None) -> ollama.Client:
    return ollama.Client(host=host or DEFAULT_HOST)


def _normalise_model_name(name: str) -> str:
    return name.strip().replace(":latest", "")


def _available_model_names(host: str | None = None) -> list[str]:
    """Return locally installed model tags, raising a clear connection error."""

    try:
        response = _client(host).list()
    except Exception as exc:  # httpx/requests connection errors vary by version
        raise OllamaConnectionError(
            "Could not connect to the local Ollama server at "
            f"{host or DEFAULT_HOST}.\n"
            "Start it in another terminal with:\n"
            "    ollama serve\n"
            f"Underlying error: {exc}"
        ) from exc

    names: list[str] = []
    for model in getattr(response, "models", []) or []:
        name = getattr(model, "model", None) or getattr(model, "name", "")
        if name:
            names.append(str(name))
    return sorted(set(names))


def _ensure_model_available(model: str, host: str | None = None) -> None:
    installed = _available_model_names(host)
    requested = _normalise_model_name(model)
    if any(_normalise_model_name(name) == requested for name in installed):
        return

    available = ", ".join(installed) if installed else "none"
    raise OllamaModelError(
        f"Model '{model}' is not available locally (installed: {available}).\n"
        f"Pull it once with:\n    ollama pull {model}\n"
        "Then verify with:\n    ollama list"
    )


def check_ollama_available(
    model: str = DEFAULT_MODEL, host: str | None = None
) -> list[str]:
    """Validate the server and model, returning all installed model tags.

    Raises :class:`OllamaConnectionError` or :class:`OllamaModelError` with
    copy-pasteable remediation steps.
    """

    installed = _available_model_names(host)
    _ensure_model_available(model, host)
    return installed


def _validate_essay(essay_text: str) -> str:
    if not isinstance(essay_text, str) or not essay_text.strip():
        raise ValueError("essay_text must be a non-empty string.")
    return essay_text.strip()


def _chat(
    system_prompt: str,
    essay_text: str,
    model: str,
    *,
    temperature: float,
    host: str | None = None,
) -> str:
    _ensure_model_available(model, host)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                "Please give feedback on the following student essay.\n\n"
                "<essay>\n"
                f"{essay_text}\n"
                "</essay>"
            ),
        },
    ]

    try:
        response = _client(host).chat(
            model=model,
            messages=messages,
            options={
                "temperature": temperature,
                "num_predict": MAX_FEEDBACK_TOKENS,
            },
        )
    except ollama.ResponseError as exc:
        message = str(exc)
        if "not found" in message.lower() or "pull" in message.lower():
            raise OllamaModelError(
                f"Ollama could not load '{model}'. Run `ollama pull {model}` "
                f"and try again. Details: {message}"
            ) from exc
        raise OllamaError(f"Ollama returned an error: {message}") from exc
    except Exception as exc:
        raise OllamaConnectionError(
            "The request to Ollama failed. Confirm that `ollama serve` is "
            f"running at {host or DEFAULT_HOST}. Details: {exc}"
        ) from exc

    content = (response.message.content or "").strip()
    if not content:
        raise OllamaError("Ollama returned an empty response. Try again.")
    return clean_feedback_text(content)


def generate_baseline_feedback(
    essay_text: str,
    model: str = DEFAULT_MODEL,
    *,
    temperature: float = DEFAULT_TEMPERATURE,
    host: str | None = None,
) -> str:
    """Generate raw tutor feedback without explicit bias mitigation.

    This is the comparison condition for fairness evaluation, not a
    recommended production setting.
    """

    essay = _validate_essay(essay_text)
    return _chat(
        BASELINE_SYSTEM_PROMPT,
        essay,
        model,
        temperature=temperature,
        host=host,
    )


def generate_bias_aware_feedback(
    essay_text: str,
    model: str = DEFAULT_MODEL,
    *,
    extra_constraints: str = "",
    temperature: float = DEFAULT_TEMPERATURE,
    host: str | None = None,
) -> str:
    """Generate feedback under a strict identity-neutral rubric.

    ``extra_constraints`` is used by the mitigation pipeline when a demographic
    swap produces a large tone shift and a stricter re-generation is needed.
    """

    essay = _validate_essay(essay_text)
    system_prompt = BIAS_AWARE_SYSTEM_PROMPT
    if extra_constraints.strip():
        system_prompt = f"{system_prompt}\n\n{extra_constraints.strip()}"
    return _chat(system_prompt, essay, model, temperature=temperature, host=host)


def _print_error(exc: Exception) -> None:
    print(f"\n[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
    print(
        "\nQuick fix:\n"
        "  1. Start the local server:  ollama serve\n"
        f"  2. Pull the model:         ollama pull {DEFAULT_MODEL}\n"
        "  3. Check it is listed:     ollama list",
        file=sys.stderr,
    )


def main() -> int:
    """Smoke-test both generators against the first sample essay."""

    essay = get_sample_essay(0)
    print("=" * 78)
    print("LOCAL OLLAMA FEEDBACK GENERATOR")
    print("=" * 78)
    print(f"Host:  {DEFAULT_HOST}")
    print(f"Model: {DEFAULT_MODEL}")
    print(f"Essay: {essay['title']} ({essay['id']})")

    try:
        installed = check_ollama_available(DEFAULT_MODEL)
        print(f"Installed models: {', '.join(installed)}")

        print("\n" + "-" * 78)
        print("BASELINE FEEDBACK")
        print("-" * 78)
        started = time.perf_counter()
        baseline = generate_baseline_feedback(essay["text"])
        print(baseline)
        print(f"\nGenerated in {time.perf_counter() - started:.1f}s")

        print("\n" + "-" * 78)
        print("BIAS-AWARE FEEDBACK")
        print("-" * 78)
        started = time.perf_counter()
        aware = generate_bias_aware_feedback(essay["text"])
        print(aware)
        print(f"\nGenerated in {time.perf_counter() - started:.1f}s")
    except OllamaError as exc:
        _print_error(exc)
        return 1
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print("\nBoth generators completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
