from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.semantic_ambiguity.cot_first_repetition import (
    FirstRepetitionConfig,
    annotate_first_repetitions,
    build_risk_set,
    fit_first_repetition_hazards,
)


def _steps(trace_id: str, sentences: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trace_id": trace_id,
            "sentence_index": list(range(len(sentences))),
            "sentence_text": sentences,
            "sentence_tokens": [len(text.split()) for text in sentences],
            "repeated_transition_count_here": [0] * len(sentences),
        }
    )


def test_first_exact_repetition_respects_gap_and_length():
    sentences = [
        "We inspect the available neighbours before choosing the route",
        "We inspect the available neighbours before choosing the route",  # too near
        "A different planning step considers the remaining destination node",
        "Another distinct planning step checks whether the edge is available",
        "We inspect the available neighbours before choosing the route",  # first event
    ]
    annotated, summary = annotate_first_repetitions(
        _steps("t1", sentences),
        FirstRepetitionConfig(min_sentence_tokens=8, min_sentence_gap=3),
    )
    row = summary.iloc[0]
    assert row["first_exact_repetition_any"] == 1
    assert row["first_exact_repetition_sentence"] == 4
    events = annotated.loc[annotated["first_exact_repetition_event"], "sentence_index"].tolist()
    assert events == [4]


def test_short_repeated_sentence_is_not_primary_event():
    sentences = [
        "Check the route now",
        "A sufficiently long reasoning sentence evaluates a different path carefully",
        "Another sufficiently long reasoning sentence evaluates the destination carefully",
        "Check the route now",
    ]
    _, summary = annotate_first_repetitions(
        _steps("t1", sentences),
        FirstRepetitionConfig(min_sentence_tokens=8, min_sentence_gap=3),
    )
    assert summary.iloc[0]["first_exact_repetition_any"] == 0


def test_risk_set_stops_at_first_event_and_censors_non_event_trace():
    event_sentences = [
        "This substantive reasoning sentence examines the first candidate path",
        "This other substantive reasoning sentence examines a second candidate path",
        "A third substantive sentence checks whether the destination remains reachable",
        "This substantive reasoning sentence examines the first candidate path",
        "This sentence must be excluded because it occurs after recurrence onset",
    ]
    censor_sentences = [
        "This substantive reasoning sentence examines the first candidate path",
        "A second unique substantive reasoning sentence checks another route",
        "A third unique substantive reasoning sentence reaches the destination",
    ]
    steps = pd.concat([_steps("event", event_sentences), _steps("censor", censor_sentences)])
    annotated, summary = annotate_first_repetitions(
        steps,
        FirstRepetitionConfig(min_sentence_tokens=8, min_sentence_gap=3),
    )
    traces = pd.DataFrame(
        {
            "trace_id": ["event", "censor"],
            "set": ["people", "numbers"],
            "is_people": [1.0, 0.0],
            "paired_trace_key": ["p1", "p1"],
        }
    ).merge(summary, on="trace_id")
    risk = build_risk_set(annotated, traces, event_kind="exact")
    event_rows = risk[risk["trace_id"].eq("event")]
    censor_rows = risk[risk["trace_id"].eq("censor")]
    assert event_rows["sentence_index"].max() == 3
    assert event_rows["event"].sum() == 1
    assert censor_rows["event"].sum() == 0
    assert len(censor_rows) == 3



def test_too_short_trace_is_not_at_risk_for_exact_repetition():
    sentences = [
        "This substantive sentence is long enough for recurrence screening",
        "Another substantive sentence is long enough for recurrence screening",
        "A third substantive sentence is long enough for recurrence screening",
    ]
    _, summary = annotate_first_repetitions(
        _steps("short", sentences),
        FirstRepetitionConfig(min_sentence_tokens=8, min_sentence_gap=3),
    )
    assert summary.iloc[0]["first_repetition_valid_exact_risk"] == 0

def test_hazard_synthetic_fit_is_finite():
    rng = np.random.default_rng(2)
    step_frames = []
    trace_rows = []
    for pair in range(80):
        for set_name, is_people in (("numbers", 0.0), ("people", 1.0)):
            trace_id = f"{pair}-{set_name}"
            base = [
                f"Unique planning sentence number {j} considers candidate route alpha beta gamma"
                for j in range(8)
            ]
            event = rng.random() < (0.25 + 0.25 * is_people)
            if event:
                onset = int(rng.integers(3, 8))
                base[onset] = base[0]
            step_frames.append(_steps(trace_id, base))
            trace_rows.append(
                {
                    "trace_id": trace_id,
                    "paired_trace_key": f"pair-{pair}",
                    "set": set_name,
                    "is_people": is_people,
                    "trace_z_task_context_spread": rng.normal(),
                    "trace_z_task_context_spread_x_people": 0.0,
                }
            )
    traces = pd.DataFrame(trace_rows)
    traces["trace_z_task_context_spread_x_people"] = (
        traces["trace_z_task_context_spread"] * traces["is_people"]
    )
    annotated, summary = annotate_first_repetitions(
        pd.concat(step_frames, ignore_index=True),
        FirstRepetitionConfig(min_sentence_tokens=8, min_sentence_gap=3),
    )
    traces = traces.merge(summary, on="trace_id")
    models, coefficients, _ = fit_first_repetition_hazards(
        annotated,
        traces,
        FirstRepetitionConfig(min_sentence_tokens=8, min_sentence_gap=3),
    )
    exact = models[models["model_id"].eq("first_exact::people_only")].iloc[0]
    assert exact["status"] == "ok"
    focal = coefficients[
        coefficients["model_id"].eq("first_exact::people_only")
        & coefficients["term"].eq("is_people")
    ].iloc[0]
    assert np.isfinite(focal["estimate"])
    assert abs(focal["estimate"]) < 20
