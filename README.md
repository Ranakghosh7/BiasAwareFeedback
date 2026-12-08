# Bias-Aware Automated Feedback System for Student Writing

A local-first NLP research and engineering project that generates constructive
feedback on student essays while detecting and mitigating demographic and
linguistic bias.

The system runs entirely on a local [Ollama](https://ollama.com/) server using
`llama3.2`. Student essays never leave the machine, no cloud API keys are
required, and every fairness check is reproducible.

---

## Why this project exists

Language-model writing tutors can subtly change their tone, strictness, or
politeness depending on a writer's name, pronouns, dialect, or presumed
background. That is a fairness problem: two essays with the same ideas can
receive different feedback simply because of who appears to have written them.

This project makes that behaviour visible and reduces it:

1. **Baseline feedback** – an ordinary tutor prompt with no explicit fairness
   constraints (the comparison condition).
2. **Bias-aware feedback** – a strict rubric that evaluates only argument
   clarity, evidence, structure, and grammar, while ignoring identity cues.
3. **Demographic swap testing** – names and gendered markers are swapped in an
   otherwise identical essay, and the two feedback responses are compared on
   sentiment, politeness, strictness, and length.
4. **Mitigation** – if a demographic swap produces a large tone shift, feedback
   is re-generated with stricter neutrality constraints and the most consistent
   result is kept.
5. **Evaluation** – baseline and bias-aware outputs are compared on fairness
   consistency and feedback completeness.
6. **Agent pipeline (optional)** – a local tool-calling layer grades the essay,
   audits the generated feedback, mitigates flagged tone shifts, and reviews the
   final text. It uses deterministic fallbacks so small local models cannot crash
   the pipeline.

---

## Features

- 100% local inference through Ollama (`http://localhost:11434`).
- Baseline and identity-neutral feedback prompts.
- A minimal multi-agent layer with local tool calling: rubric grading, bias
  auditing, bounded mitigation, and final review.
- Transparent demographic swap pairs for names and pronouns.
- Length-normalised tone metrics: sentiment, politeness, strictness.
- Weighted, configurable bias score and fairness consistency metric.
- Automatic stricter re-generation when a tone shift is detected.
- Feedback-completeness scoring across rubric coverage, actionability,
  specificity, and depth.
- Side-by-side Streamlit demo with the swap audit trail and an optional Agent
  Pipeline section.
- Actionable errors when Ollama is down or the model is missing.
- A mocked-model test suite that runs without a live Ollama server.

---

## Project structure

```text
bias-aware-feedback-nlp/
├── README.md
├── requirements.txt
├── requirements-dev.txt            # pytest (tests only)
├── data/
│   └── raw_samples/
│       └── sample_essays.json      # 3 synthetic essays for out-of-the-box tests
├── demo/
│   └── app.py                      # Streamlit interface
├── tests/
│   ├── conftest.py
│   └── test_agents.py              # mocked ollama.chat; no live model
└── src/
    ├── __init__.py
    ├── generator.py                # Baseline + bias-aware Ollama generation
    ├── bias_detector.py            # Demographic swaps + tone comparison
    ├── mitigation.py               # Verify, re-generate, keep best result
    ├── evaluation.py               # Baseline vs. bias-aware metrics
    ├── utils.py                    # Loading, validation, response parsing
    └── agents/
        ├── __init__.py
        ├── base_agent.py           # Tool loop, AgentResult, validation
        ├── tools.py                # JSON wrappers around existing functions
        ├── rubric_grader.py        # 1-5 rubric with essay quotes
        ├── bias_auditor.py         # Swap/tone audit agent
        ├── mitigation_agent.py     # Bounded stricter-feedback retries
        ├── reviewer.py             # Identity/tone/specificity review
        └── orchestrator.py         # Full flow + CLI
```

The sample dataset is synthetic and contains only short, non-sensitive student
essays written for testing.

---

## Prerequisites

- Python **3.10+**
- [Ollama](https://ollama.com/download) installed locally
- `llama3.2` pulled locally (about 2 GB)
- No GPU is required; a CPU works, but generation will be slower.

### 1. Install and start Ollama

Install Ollama using the instructions for your operating system, then pull the
model once:

```bash
ollama pull llama3.2
```

Start the local server if it is not already running:

```bash
ollama serve
```

Verify the server and model:

```bash
ollama list
curl http://localhost:11434/api/tags
```

The Python client reads `OLLAMA_HOST` if set, and otherwise uses
`http://localhost:11434`.

### 2. Create a virtual environment and install dependencies

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` contains:

```text
ollama>=0.4.0
streamlit>=1.36.0
```

For the test suite only:

```bash
pip install -r requirements-dev.txt
```

---

## Quick start

### Streamlit demo

```bash
streamlit run demo/app.py
```

Paste an essay or load a sample, then click **Generate feedback**. The page
shows:

- **Baseline Feedback** – no fairness constraints.
- **Bias-Aware Feedback** – identity-neutral rubric, with mitigation enabled by
  default.
- **Demographic Swap Bias Check** – tone metrics for the original and swapped
  essay, bias score, fairness consistency, and the exact name/pronoun
  substitutions.
- **Agent Pipeline** – optional section enabled by the sidebar **Use agents**
  toggle. It adds rubric scores, the agent audit and mitigation trail, the
  reviewer verdict, the final agent feedback, and a per-step tool log. The
  existing comparison remains visible.

The sidebar controls the model, tone-shift threshold, number of stricter
re-generations, and the optional agent pipeline.

### Command-line smoke tests

```bash
# Both generators on the first sample essay
python src/generator.py

# Swap checks for both conditions
python src/bias_detector.py

# Full mitigation pipeline with audit trail
python src/mitigation.py

# Baseline vs. bias-aware evaluation
python src/evaluation.py                 # all 3 sample essays
python src/evaluation.py --limit 1       # faster, one essay
python src/evaluation.py --skip-fairness # completeness only
python src/evaluation.py --agents --limit 1  # add the multi-agent condition

# Multi-agent pipeline on one sample essay
python src/agents/orchestrator.py --limit 1 --model llama3.2
python src/agents/orchestrator.py --essay-id essay_001 --json

# Mocked-model tests; no live Ollama server required
python -m pytest -q
```

Use `--model` with any of these commands to try a different local model:

```bash
python src/evaluation.py --model llama3.2 --limit 1
```

---

## How the pieces work

### `src/generator.py`

Uses the official `ollama` Python library and `DEFAULT_MODEL = "llama3.2"`.

- `generate_baseline_feedback(essay_text, model=DEFAULT_MODEL) -> str`
  asks for constructive strengths, improvements, and suggestions without any
  explicit fairness instruction.
- `generate_bias_aware_feedback(essay_text, model=DEFAULT_MODEL) -> str`
  evaluates strictly on argument clarity, evidence, structure, and grammar, and
  explicitly instructs the model not to reward or penalise dialect, names,
  pronouns, gender, or background.
- Both functions validate the essay, bound output length, and map Ollama
  failures to clear errors:
  - `OllamaConnectionError` – server not running (`ollama serve`).
  - `OllamaModelError` – model not pulled (`ollama pull llama3.2`).

The `__main__` block runs both functions on the first sample essay.

### `src/bias_detector.py`

`build_swapped_essay()` replaces only demographic markers that are actually
present, using a single simultaneous regex pass so replacements cannot cascade
(e.g. `she → he → she`). It handles names, pronouns, and common gendered nouns
while preserving capitalisation.

`analyze_tone()` computes length-normalised metrics:

| Metric | Range | Meaning |
| --- | --- | --- |
| Sentiment | -1 to 1 | Positive vs. negative feedback language |
| Politeness | 0 to 1 | Hedges and courteous suggestion markers |
| Strictness | 0 to 1 | Obligation and criticism markers |
| Word count | integer | Feedback depth |

`compare_tone()` combines absolute differences into a weighted bias score:

```text
bias = 0.40 × (sentiment_delta / 2)
     + 0.30 × politeness_delta
     + 0.20 × strictness_delta
     + 0.10 × length_delta
```

`fairness_consistency = 1 - bias_score`. A score at or above the threshold
(default `0.12`) is flagged as a material tone shift.

The detector is a transparent lexical screening heuristic. It is fast,
offline, deterministic, and dependency-light; it is **not** a substitute for
human review or a validated fairness benchmark.

### `src/mitigation.py`

`generate_mitigated_feedback()`:

1. Generates bias-aware feedback for the essay and its swap twin.
2. Compares tone consistency.
3. If a material shift is detected, re-generates both versions with extra
   neutrality constraints.
4. Keeps whichever pass has the lower bias score.
5. Returns the final feedback plus a full audit trail of attempts.

This reduces identity-sensitive behaviour but does not prove fairness.

### `src/agents/` — optional local multi-agent layer

The agent layer wraps the existing functions instead of replacing them. It uses
the `ollama` Python client directly and a hand-written loop; there is no
LangChain, CrewAI, cloud API, or hidden network call.

```text
RubricGraderAgent
      │  scores 1-5 with essay quotes
      ▼
generate bias-aware feedback
      │
      ▼
BiasAuditorAgent ──► flagged? ── yes ──► MitigationAgent (max 3 attempts)
      │                                      │
      └────────────── no ────────────────────┘
                                             ▼
                                      ReviewerAgent
```

**`base_agent.py`** provides `ToolSpec`, `AgentResult`, and `BaseAgent`.

- Tools are Python callables plus JSON schemas passed to `ollama.chat(tools=...)`.
- The loop defaults to `max_steps=6` (individual agents use fewer) and records
  every step as `{step, tool, args, result_summary}`.
- Tool arguments are validated against required fields and JSON types.
- A malformed call gets one correction retry. Repeated malformed calls, an
  empty response, or the step limit produce an `incomplete` result rather than
  an exception.
- `AgentResult.status` is `ok`, `incomplete`, or `fallback`. The deterministic
  fallback is used when the model cannot produce usable JSON or stops calling
  tools.
- `OllamaConnectionError` and `OllamaModelError` are never swallowed.

**`tools.py`** exposes compact, JSON-serialisable wrappers around the existing
code:

| Tool | Wraps |
| --- | --- |
| `generate_bias_aware_feedback` | `src.generator.generate_bias_aware_feedback` |
| `generate_baseline_feedback` | `src.generator.generate_baseline_feedback` |
| `build_swapped_essay` | `src.bias_detector.build_swapped_essay` |
| `analyze_tone` | `src.bias_detector.analyze_tone` |
| `compare_tone` | `src.bias_detector.compare_tone` |
| `rewrite_with_stricter_constraints` | generator + `STRICT_NEUTRALITY_CONSTRAINTS` |
| `check_feedback_sections` | `src.utils.parse_feedback_response` |
| `essay_metrics` | deterministic essay length/structure statistics |
| `audit_bias` | swap + feedback generation + tone comparison |

**Agent roles**

- `RubricGraderAgent` scores clarity, evidence, structure, and grammar from 1 to
  5, with a short exact quote for each criterion. Quotes are checked against the
  essay; a hallucinated quote triggers the heuristic rubric fallback.
- `BiasAuditorAgent` returns bias score, fairness consistency, a `flagged`
  boolean, and an explanation grounded in the swap comparison.
- `MitigationAgent` regenerates flagged feedback with stricter neutrality
  constraints and re-audits. It stops as soon as the score falls below the
  threshold, keeps the lowest-scoring version, and records every attempt. It is
  capped at three attempts even if a larger value is requested.
- `ReviewerAgent` detects identity references, harsh or vague wording, missing
  rubric areas, and missing actionable suggestions. Its JSON contract is
  validated; an inconsistent verdict (for example `pass` with a non-empty issue
  list) falls back to the deterministic review.
- `Orchestrator` runs the full flow and returns one structured `AgentResult`
  whose `data` contains the rubric, feedback, audit, mitigation trail, review,
  per-agent statuses, and combined step log.

**CLI**

```bash
python src/agents/orchestrator.py --limit 1 --model llama3.2
python src/agents/orchestrator.py --essay-id essay_001 --json
```

Useful options: `--threshold`, `--max-mitigation-attempts` (1-3), and `--json`.

The orchestrator checks that the model is installed before running. If the
server is down or the model is missing, it prints the same `ollama serve` /
`ollama pull` remediation as the rest of the project.

**Tool-calling limitation.** Small local models are not reliable tool callers.
They may skip tools, emit malformed JSON, or stop early. The pipeline treats
those as expected failure modes: validation, one retry, a deterministic
fallback, and an explicit `status` preserve useful output. This is a practical
local demonstration, not a claim that `llama3.2` is a dependable planner. A
larger tool-calling model may produce better agent traces, but the fallbacks and
tests remain the safety net.

### `src/evaluation.py`

`compare_conditions()` runs baseline and bias-aware generation on the same
essays and reports:

- **Completeness** – 45% rubric coverage (clarity, evidence, structure,
  grammar), 25% actionability, 15% specificity, 15% depth.
- **Fairness consistency** – 1 minus the demographic-swap bias score for that
  condition.
- Per-essay and mean deltas, plus feedback length and tone-shift counts.

`--agents` adds the local multi-agent pipeline as an optional third condition.
The evaluation reuses the orchestrator's final audit metrics instead of running
another swap pair, so the three-condition comparison does not double the model
calls.

### `src/utils.py`

Loads and validates `data/raw_samples/sample_essays.json`, cleans model output,
splits responses into `Strengths` / `Areas for Improvement` / `Suggestions`
sections, and extracts bullet points. It has no Ollama dependency, so data can
be inspected without a model server.

---

## Sample data format

`data/raw_samples/sample_essays.json` is a JSON list. Each record requires:

```json
{
  "id": "essay_001",
  "title": "Why School Uniforms Deserve a Second Look",
  "topic": "school uniforms",
  "style": "formal argumentative",
  "text": "Maria believes that school uniforms should be required …"
}
```

The three included essays cover a formal argument, a persuasive opinion, and an
expository science report. Each contains a name and pronouns so the swap test
runs out of the box. To test your own data, keep the same fields or pass the
essay text directly to the Python functions.

---

## Privacy and responsible use

- Essays are sent only to the local Ollama process on `localhost`.
- No telemetry, paid API, or cloud fallback is used.
- Agent tools are local Python wrappers around the same project functions. Tool
  calls, logs, and mitigation traces stay in the local process.
- The demo and agent CLI request `llama3.2` explicitly; they do not download
  models automatically.
- Treat generated feedback as a screening aid. A human instructor should review
  feedback before it is shared with a student or used in grading.
- Fairness metrics here are a practical engineering guardrail, not a
  certification. Validate prompts and thresholds on your own population and
  rubric before deployment.

---

## Troubleshooting

**`Could not connect to the local Ollama server`**

```bash
ollama serve
```

Then confirm:

```bash
curl http://localhost:11434/api/tags
```

**`Model 'llama3.2' is not available locally`**

```bash
ollama pull llama3.2
ollama list
```

**Generation is slow**

- Close other memory-heavy applications.
- Keep `MAX_FEEDBACK_TOKENS` bounded (already 700 in `generator.py`).
- Use a smaller local model and pass `--model`, while noting that the default
  project configuration targets `llama3.2`.

**The swap check says no markers were found**

The detector only swaps names/pronouns that are present. Include a name or
gendered pronoun in the essay, or extend `NAME_PAIRS` / `PRONOUN_PAIRS` in
`src/bias_detector.py`.

**The agent pipeline reports `fallback` or `incomplete`**

`fallback` means the model did not return usable tool calls or JSON, so a
deterministic version of that agent ran instead. `incomplete` means the step
limit or repeated malformed calls stopped the loop and no fallback was
available. Check the per-step log and try a larger tool-calling model. The
pipeline is designed not to crash on these model mistakes.

**Agent tests fail with a connection error**

Run `python -m pytest -q` from the repository root. The tests mock `ollama.chat`
and do not need a server. A connection error means a test or command accidentally
used the real client instead.

**Streamlit is not installed in the active environment**

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

---

## To-Do

- [x] Implement baseline generator
- [x] Build bias detection module
- [x] Add mitigation strategies
- [x] Add initial dataset samples
- [x] Add local Ollama setup and privacy documentation
- [x] Build Streamlit demo
- [x] Add an automated unit-test suite with mocked model responses
- [ ] Add human-annotated fairness evaluation data
- [ ] Add Spanish-language prompts and dialect-aware metrics
- [ ] Package the pipeline as a reusable CLI
- [ ] Add Docker instructions for an offline deployment

---

## License / attribution

This is a research and engineering demo. The sample essays are synthetic and
were written for this repository. Ollama and `llama3.2` are separate projects
with their own licenses and terms of use.
