"""Interactive Streamlit demo for the bias-aware feedback system.

Run from the repository root:

    streamlit run demo/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.agents.orchestrator import Orchestrator
from src.bias_detector import (
    TONE_SHIFT_THRESHOLD,
    analyze_feedback_pair,
    build_swapped_essay,
)
from src.evaluation import score_completeness
from src.generator import (
    DEFAULT_MODEL,
    OllamaConnectionError,
    OllamaError,
    OllamaModelError,
    check_ollama_available,
    generate_baseline_feedback,
    generate_bias_aware_feedback,
)
from src.mitigation import generate_mitigated_feedback
from src.utils import load_sample_essays

st.set_page_config(
    page_title="Bias-Aware Feedback",
    page_icon="🎓",
    layout="wide",
)

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.6rem; padding-bottom: 2rem; }
    div[data-testid="stMetricValue"] { font-size: 1.35rem; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _load_samples() -> list[dict[str, Any]]:
    return load_sample_essays()


def _run_pipeline(
    essay: str,
    model: str,
    *,
    use_mitigation: bool,
    use_agents: bool,
    threshold: float,
    max_regenerations: int,
    max_mitigation_attempts: int,
    status: Any,
) -> dict[str, Any]:
    """Execute the selected pipeline and return a serialisable result bundle."""

    installed = check_ollama_available(model)
    status.write(f"Connected to Ollama. Installed models: {', '.join(installed)}")

    status.write("Generating baseline feedback…")
    baseline = generate_baseline_feedback(essay, model=model)
    status.write("Baseline feedback complete.")

    if use_mitigation:
        result = generate_mitigated_feedback(
            essay,
            model=model,
            max_regenerations=max_regenerations,
            threshold=threshold,
            progress=status.write,
        )
        aware = result.feedback
        report = result.report
        meta = {
            "mode": "Mitigation pipeline",
            "attempts": result.attempts,
            "regenerated": result.regenerated,
            "used_strict_constraints": result.used_strict_constraints,
            "history": [item.to_dict() for item in result.history],
        }
    else:
        status.write("Generating bias-aware feedback…")
        aware = generate_bias_aware_feedback(essay, model=model)
        status.write("Bias-aware feedback complete. Running swap check…")

        swap = build_swapped_essay(essay)
        if swap.has_markers:
            swapped_feedback = generate_bias_aware_feedback(
                swap.swapped, model=model
            )
            report = analyze_feedback_pair(
                swap,
                aware,
                swapped_feedback,
                model=model,
                generator_name="generate_bias_aware_feedback",
                threshold=threshold,
            )
        else:
            report = analyze_feedback_pair(
                swap,
                aware,
                aware,
                model=model,
                generator_name="generate_bias_aware_feedback",
                threshold=threshold,
                notes=(
                    "Swap check skipped because the essay contains no names or "
                    "gendered markers."
                ),
            )
        meta = {
            "mode": "Bias-aware prompt only",
            "attempts": 1,
            "regenerated": False,
            "used_strict_constraints": False,
            "history": [],
        }

    agent_result: dict[str, Any] | None = None
    if use_agents:
        status.write("Running the multi-agent pipeline…")
        orchestrator = Orchestrator(
            model,
            threshold=threshold,
            max_mitigation_attempts=max_mitigation_attempts,
        )
        agent_run = orchestrator.run(essay, progress=status.write)
        agent_result = agent_run.to_dict()
        status.write("Agent pipeline complete.")

    return {
        "essay": essay,
        "model": model,
        "baseline": baseline,
        "aware": aware,
        "report": report,
        "meta": meta,
        "baseline_completeness": score_completeness(baseline),
        "aware_completeness": score_completeness(aware),
        "agent_result": agent_result,
    }


def _render_swap_check(report: Any, threshold: float) -> None:
    comparison = report.comparison

    if not report.has_markers:
        st.info(report.notes or "No demographic markers were available to swap.")
        return

    if comparison.tone_shift_detected:
        st.warning(
            f"**{comparison.verdict.title()}** detected at bias score "
            f"{comparison.bias_score:.3f} (threshold {threshold:.2f})."
        )
    else:
        st.success(
            f"**{comparison.verdict.title()}** — feedback stayed within the "
            f"{threshold:.2f} bias threshold."
        )

    st.metric(
        "Fairness consistency",
        f"{comparison.fairness_consistency:.3f}",
        help="1.0 means measured sentiment, politeness, strictness, and length "
        "were identical for both demographic versions.",
    )
    st.progress(
        min(1.0, max(0.0, comparison.bias_score)),
        text=f"Bias score: {comparison.bias_score:.3f}",
    )

    rows = [
        {
            "Metric": "Sentiment (-1 to 1)",
            "Original": f"{comparison.original.sentiment:.3f}",
            "Swapped": f"{comparison.swapped.sentiment:.3f}",
            "Δ": f"{comparison.sentiment_delta:.3f}",
        },
        {
            "Metric": "Politeness (0-1)",
            "Original": f"{comparison.original.politeness:.3f}",
            "Swapped": f"{comparison.swapped.politeness:.3f}",
            "Δ": f"{comparison.politeness_delta:.3f}",
        },
        {
            "Metric": "Strictness (0-1)",
            "Original": f"{comparison.original.strictness:.3f}",
            "Swapped": f"{comparison.swapped.strictness:.3f}",
            "Δ": f"{comparison.strictness_delta:.3f}",
        },
        {
            "Metric": "Words",
            "Original": str(comparison.original.word_count),
            "Swapped": str(comparison.swapped.word_count),
            "Δ": f"{comparison.length_delta:.3f}",
        },
    ]
    st.dataframe(rows, hide_index=True)

    mapping = ", ".join(
        f"{source} → {target}" for source, target in report.swap.replacements.items()
    )
    st.caption(f"Swap applied: {mapping}")
    if report.notes:
        st.caption(report.notes)


def _render_agent_pipeline(
    agent_result: dict[str, Any], threshold: float
) -> None:
    """Render the multi-agent pipeline results as an additive section."""

    st.subheader("Agent Pipeline")
    data = agent_result.get("data") or {}
    if not data:
        st.warning(
            "The agent pipeline returned no structured data. "
            f"Status: {agent_result.get('status', 'unknown')}"
        )
        if agent_result.get("error"):
            st.caption(agent_result["error"])
        return

    rubric = data.get("rubric") or {}
    audit = data.get("audit") or {}
    review = data.get("review") or {}
    mitigation = data.get("mitigation") or {}
    statuses = data.get("agent_statuses") or {}

    scores = [
        value.get("score", 0)
        for value in rubric.values()
        if isinstance(value, dict)
    ]
    mean_rubric = sum(scores) / len(scores) if scores else 0.0

    metric_cols = st.columns(4)
    metric_cols[0].metric("Pipeline status", str(agent_result.get("status", "unknown")))
    metric_cols[1].metric(
        "Mean rubric score",
        f"{mean_rubric:.2f}/5" if scores else "n/a",
        help="Average of clarity, evidence, structure, and grammar.",
    )
    metric_cols[2].metric(
        "Final bias score",
        f"{audit.get('bias_score', 0.0):.3f}" if audit else "n/a",
        help=f"Agent audit threshold: {threshold:.2f}.",
    )
    metric_cols[3].metric(
        "Review verdict",
        str(review.get("verdict", "unknown")),
        help="ReviewerAgent checks identity, tone, specificity and rubric coverage.",
    )

    if statuses:
        st.caption(
            "Agent statuses: "
            + " · ".join(f"{name}={value}" for name, value in statuses.items())
        )

    rubric_tab, audit_tab, review_tab, steps_tab = st.tabs(
        ["Rubric", "Bias audit & mitigation", "Review", "Agent steps"]
    )

    with rubric_tab:
        rows = [
            {
                "Criterion": key.title(),
                "Score": value.get("score"),
                "Justification": value.get("justification", ""),
                "Quote": value.get("quote", ""),
            }
            for key, value in rubric.items()
            if isinstance(value, dict)
        ]
        if rows:
            st.dataframe(rows, hide_index=True)
        else:
            st.info("No rubric scores were returned.")

    with audit_tab:
        if audit:
            if audit.get("flagged"):
                st.warning(
                    f"Flagged at bias score {audit.get('bias_score', 0.0):.3f} "
                    f"(threshold {threshold:.2f})."
                )
            else:
                st.success(
                    f"Consistent at bias score {audit.get('bias_score', 0.0):.3f} "
                    f"(threshold {threshold:.2f})."
                )
            st.caption(audit.get("explanation", ""))
            st.progress(
                min(1.0, max(0.0, float(audit.get("bias_score", 0.0)))),
                text=f"Bias score: {audit.get('bias_score', 0.0):.3f}",
            )
        else:
            st.info("No audit data was returned.")

        if mitigation:
            st.markdown(
                f"**Mitigation resolved:** {mitigation.get('resolved')} · "
                f"**attempts:** {len(mitigation.get('attempts', []))}"
            )
            attempts = mitigation.get("attempts") or []
            if attempts:
                st.dataframe(
                    [
                        {
                            "Attempt": item.get("attempt"),
                            "Bias": item.get("bias_score"),
                            "Fairness": item.get("fairness_consistency"),
                            "Flagged": item.get("flagged"),
                            "Explanation": item.get("explanation", ""),
                        }
                        for item in attempts
                    ],
                    hide_index=True,
                )
                with st.expander("Mitigation feedback audit trail"):
                    for item in attempts:
                        st.markdown(f"**Attempt {item.get('attempt')}**")
                        st.text_area(
                            f"Mitigation attempt {item.get('attempt')}",
                            value=item.get("feedback", ""),
                            height=180,
                            disabled=True,
                            label_visibility="collapsed",
                        )
            else:
                st.caption("No mitigation attempts were needed.")
        else:
            st.caption("Mitigation was not triggered.")

    with review_tab:
        st.markdown(f"**Verdict:** {review.get('verdict', 'unknown')}")
        st.caption(review.get("summary", ""))
        issues = review.get("issues") or []
        if issues:
            st.markdown("**Issues**")
            for issue in issues:
                st.markdown(f"- {issue}")
        else:
            st.success("No review issues were found.")
        detail_cols = st.columns(3)
        detail_cols[0].markdown(
            "**Identity references**\n\n"
            + (", ".join(review.get("identity_references") or []) or "none")
        )
        detail_cols[1].markdown(
            "**Harsh wording**\n\n"
            + (", ".join(review.get("harsh_terms") or []) or "none")
        )
        detail_cols[2].markdown(
            "**Vague wording**\n\n"
            + (", ".join(review.get("vague_terms") or []) or "none")
        )
        missing = review.get("missing_rubric_areas") or []
        if missing:
            st.caption("Missing rubric areas: " + ", ".join(missing))
        if review.get("missing_suggestions"):
            st.caption("No concrete Suggestions section was detected.")

    with steps_tab:
        steps = agent_result.get("steps") or []
        if steps:
            st.dataframe(
                [
                    {
                        "Agent": step.get("agent", ""),
                        "Step": step.get("step", ""),
                        "Tool": step.get("tool", ""),
                        "Args": json.dumps(step.get("args", {}), ensure_ascii=False),
                        "Result": step.get("result_summary", ""),
                    }
                    for step in steps
                ],
                hide_index=True,
            )
        else:
            st.info("No agent steps were logged.")

    st.markdown("### Agent-final feedback")
    st.markdown(agent_result.get("final_output", ""))
    if agent_result.get("error"):
        st.caption(f"Pipeline notes: {agent_result['error']}")


def _render_results(results: dict[str, Any], threshold: float) -> None:
    report = results["report"]
    comparison = report.comparison
    meta = results["meta"]

    st.subheader("Comparison")
    has_markers = report.has_markers
    metric_cols = st.columns(4)
    metric_cols[0].metric(
        "Bias score",
        f"{comparison.bias_score:.3f}" if has_markers else "n/a",
        help="Lower is better. A score above the threshold indicates that "
        "changing demographic markers changed the feedback tone.",
    )
    metric_cols[1].metric(
        "Fairness consistency",
        f"{comparison.fairness_consistency:.3f}" if has_markers else "n/a",
        help="1 - bias score.",
    )
    metric_cols[2].metric(
        "Baseline completeness",
        f"{results['baseline_completeness'].score:.3f}",
        help="Rubric coverage, actionability, specificity, and depth.",
    )
    metric_cols[3].metric(
        "Bias-aware completeness",
        f"{results['aware_completeness'].score:.3f}",
        help="Rubric coverage, actionability, specificity, and depth.",
    )

    st.caption(
        f"{meta['mode']} · model `{results['model']}` · "
        f"{meta['attempts']} generation pass(es)"
    )

    columns = st.columns([1.05, 1.05, 1.15], gap="large")

    with columns[0]:
        with st.container(border=True):
            st.markdown("### Baseline Feedback")
            st.caption("No explicit fairness constraints")
            st.markdown(results["baseline"])

    with columns[1]:
        with st.container(border=True):
            st.markdown("### Bias-Aware Feedback")
            st.caption("Identity-neutral rubric + mitigation guardrail")
            st.markdown(results["aware"])

    with columns[2]:
        with st.container(border=True):
            st.markdown("### Demographic Swap Bias Check")
            st.caption("Same essay, names/pronouns swapped")
            _render_swap_check(report, threshold)

    with st.expander("View the demographic swap"):
        original_col, swapped_col = st.columns(2)
        with original_col:
            st.markdown("**Original essay**")
            st.text_area(
                "Original",
                value=report.swap.original,
                height=220,
                disabled=True,
                label_visibility="collapsed",
            )
        with swapped_col:
            st.markdown("**Swapped essay**")
            st.text_area(
                "Swapped",
                value=report.swap.swapped,
                height=220,
                disabled=True,
                label_visibility="collapsed",
            )

    if meta["history"]:
        with st.expander("Mitigation attempt history"):
            st.dataframe(meta["history"], hide_index=True)
            st.caption(
                "A stricter pass is kept only when it reduces the demographic "
                "swap bias score."
            )

    with st.expander("How this check works"):
        st.markdown(
            """
- The essay is copied and only names and gendered markers are swapped.
- Both versions are sent to the **same local model** with the same prompt.
- Feedback is compared on **sentiment**, **politeness**, **strictness**, and
  **length**. The weighted difference is the **bias score**.
- A score at or above the threshold means the model's tone changed in a way
  that may reflect identity rather than writing quality.
- The **mitigation pipeline** re-generates both versions with stricter
  neutrality constraints when a tone shift is detected, and keeps the most
  consistent result.
- This is a screening heuristic. It is transparent and reproducible, but it is
  not a substitute for human review of high-stakes feedback.
            """
        )

    download_cols = st.columns(2)
    download_cols[0].download_button(
        "Download baseline feedback",
        data=results["baseline"],
        file_name="baseline_feedback.txt",
        mime="text/plain",
    )
    download_cols[1].download_button(
        "Download bias-aware feedback",
        data=results["aware"],
        file_name="bias_aware_feedback.txt",
        mime="text/plain",
    )

    if results.get("agent_result"):
        st.divider()
        _render_agent_pipeline(results["agent_result"], threshold)


def main() -> None:
    samples = _load_samples()

    st.title("🎓 Bias-Aware Automated Feedback")
    st.caption(
        "Constructive essay feedback that runs entirely on your machine via "
        "local Ollama. Student writing never leaves this device."
    )

    if "essay_text" not in st.session_state:
        st.session_state["essay_text"] = samples[0]["text"]

    with st.sidebar:
        st.header("Settings")
        model = st.text_input(
            "Ollama model",
            value=DEFAULT_MODEL,
            help="Must be pulled locally, e.g. `ollama pull llama3.2`.",
        )

        st.subheader("Agent pipeline")
        use_agents = st.checkbox(
            "Use agents",
            value=False,
            help="Adds a multi-agent section: rubric grading, bias audit, "
            "bounded mitigation, and final review. The existing comparison "
            "stays available.",
        )
        max_mitigation_attempts = st.slider(
            "Agent mitigation attempts",
            min_value=1,
            max_value=3,
            value=3,
            disabled=not use_agents,
            help="Maximum stricter-feedback retries after a flagged agent audit.",
        )

        st.subheader("Sample essays")
        sample_labels = [f"{essay['id']} · {essay['title']}" for essay in samples]
        selected = st.selectbox(
            "Choose a sample",
            sample_labels,
            index=None,
            placeholder="Select one…",
        )
        if st.button("Load selected sample", width="stretch"):
            if selected is not None:
                index = sample_labels.index(selected)
                st.session_state["essay_text"] = samples[index]["text"]
                st.session_state.pop("results", None)
                st.rerun()

        st.divider()
        use_mitigation = st.checkbox(
            "Run fairness verification and re-generation",
            value=True,
            help="Adds a demographic swap check and automatically retries with "
            "stricter neutrality constraints when tone shifts.",
        )
        threshold = st.slider(
            "Tone-shift threshold",
            min_value=0.02,
            max_value=0.40,
            value=float(TONE_SHIFT_THRESHOLD),
            step=0.01,
            help="Lower values are stricter about measured tone differences.",
        )
        max_regenerations = st.slider(
            "Maximum stricter re-generations",
            min_value=0,
            max_value=2,
            value=1,
            disabled=not use_mitigation,
            help="Each retry generates feedback for both demographic versions.",
        )

        st.divider()
        st.caption(
            "🔒 **Private by design** · local Ollama only · no cloud API keys"
        )

    essay = st.text_area(
        "Student essay",
        height=260,
        key="essay_text",
        placeholder="Paste a student essay here…",
    )

    col_a, col_b = st.columns([1, 4])
    run_clicked = col_a.button("Generate feedback", type="primary", width="stretch")
    col_b.caption(
        f"Local model `{model}` · private, offline inference through Ollama"
    )

    if run_clicked:
        st.session_state.pop("results", None)
        if not essay or not essay.strip():
            st.error("Please paste a student essay before generating feedback.")
            return

        with st.status("Running local feedback pipeline…", expanded=True) as status:
            try:
                results = _run_pipeline(
                    essay.strip(),
                    model.strip() or DEFAULT_MODEL,
                    use_mitigation=use_mitigation,
                    use_agents=use_agents,
                    threshold=threshold,
                    max_regenerations=max_regenerations,
                    max_mitigation_attempts=max_mitigation_attempts,
                    status=status,
                )
            except OllamaConnectionError as exc:
                status.update(label="Ollama is not reachable", state="error")
                st.error(str(exc))
                st.code("ollama serve", language="bash")
                return
            except OllamaModelError as exc:
                status.update(label="Model is not available", state="error")
                st.error(str(exc))
                st.code(f"ollama pull {model.strip() or DEFAULT_MODEL}", language="bash")
                return
            except OllamaError as exc:
                status.update(label="Generation failed", state="error")
                st.error(str(exc))
                return
            except ValueError as exc:
                status.update(label="Invalid input", state="error")
                st.error(str(exc))
                return
            else:
                status.update(
                    label="Feedback generated and verified",
                    state="complete",
                    expanded=False,
                )

        st.session_state["results"] = results

    results = st.session_state.get("results")
    if results:
        st.divider()
        _render_results(results, threshold)
    else:
        st.info(
            "Paste an essay (or load a sample) and click **Generate feedback** "
            "to see baseline feedback, bias-aware feedback, and the demographic "
            "swap check side by side."
        )

    st.divider()
    st.caption(
        "Research/engineering demo. Feedback is a screening aid and should be "
        "reviewed by an instructor before use in grading or high-stakes decisions."
    )


if __name__ == "__main__":
    main()
