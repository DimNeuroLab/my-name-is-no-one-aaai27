from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.semantic_ambiguity.cot_recurrence_mechanism import (
    RepetitionConfig,
    aggregate_representation_to_traces,
    choose_join_spec,
    extract_repetition_metrics,
    materialise_trace_analysis_columns,
    shapley_suppression,
)


def test_extracts_surface_and_transition_recurrence():
    text = (
        "We try Mia → Riley → Harper → Grace. "
        "This route does not work because Grace is blocked. "
        "We try Mia → Riley → Harper → Grace again. "
        "This route does not work because Grace is blocked."
    )
    config = RepetitionConfig(
        min_sentence_tokens=4,
        min_repeated_span=5,
        severe_loop_min_span=5,
        severe_loop_min_fraction=0.01,
        semantic_enabled=False,
    )
    summary, steps = extract_repetition_metrics(text, config)
    assert summary["loop_detected"]
    assert summary["exact_repeated_sentence_count"] >= 1
    assert summary["repeated_transition_occurrences"] >= 3
    assert summary["longest_repeated_token_span"] >= 5
    assert not steps.empty


def test_nonrepetitive_trace_is_not_flagged():
    text = (
        "Start at Mia and inspect the neighbours. "
        "Move to Riley because it leads toward Harper. "
        "Then continue through Grace and finish at Emily."
    )
    summary, _ = extract_repetition_metrics(
        text,
        RepetitionConfig(min_sentence_tokens=4, semantic_enabled=False),
    )
    assert not summary["loop_detected"]
    assert summary["exact_repeated_sentence_count"] == 0
    assert summary["repeated_transition_occurrences"] == 0


def test_join_and_trace_aggregation():
    traces = pd.DataFrame(
        {
            "trace_id": ["t1", "t2"],
            "set": ["people", "numbers"],
            "graph_key": ["g1", "g1"],
            "task_desc_id": ["0", "0"],
            "reasoning": ["a", "b"],
            "loop_detected": [1, 0],
            "reasoning_tokens": [10, 8],
        }
    )
    decisions = pd.DataFrame(
        {
            "set": ["people", "people", "numbers", "numbers"],
            "graph_key": ["g1", "g1", "g1", "g1"],
            "task_desc_id": ["0", "0", "0", "0"],
            "decision_index": [0, 1, 0, 1],
            "item": ["Mia", "Riley", "17", "31"],
            "z_task_context_spread": [1.0, 3.0, -1.0, 1.0],
            "z_energy_distance": [0.1, 0.3, -0.1, 0.1],
            "z_knn_mixing": [0.2, 0.4, 0.0, 0.2],
            "z_relative_shift": [0.5, 0.7, -0.5, -0.3],
            "z_generic_spread": [0.6, 0.8, -0.6, -0.4],
            "z_centroid_shift": [0.7, 0.9, -0.7, -0.5],
        }
    )
    spec, audit = choose_join_spec(traces, decisions)
    assert spec.label in {"set+graph_key+task_desc_id", "set+graph_key"}
    assert audit.loc[audit["join_spec"].eq(spec.label), "coverage"].iloc[0] == 1.0
    merged, match = aggregate_representation_to_traces(
        traces, decisions, spec, early_decisions=1
    )
    assert match["representation_matched"].all()
    people = merged.loc[merged["set"].eq("people")].iloc[0]
    assert people["trace_mean__z_task_context_spread"] == 2.0
    assert people["trace_max__z_task_context_spread"] == 3.0
    assert people["trace_early_mean__z_task_context_spread"] == 1.0
    analysed = materialise_trace_analysis_columns(merged, "mean")
    assert "trace_z_task_context_spread" in analysed
    assert np.isfinite(analysed["trace_z_task_context_spread"]).all()


def test_shapley_decomposition_sums_to_total_change():
    blocks = ["energy", "knn", "relative_shift", "shift_spread"]
    contributions = {"energy": 0.1, "knn": 0.2, "relative_shift": -0.05, "shift_spread": 0.15}
    rows = []
    from itertools import combinations

    for size in range(5):
        for combo in combinations(blocks, size):
            label = "+".join(combo) if combo else "none"
            beta = 0.3 + sum(contributions[b] for b in combo)
            rows.append(
                {
                    "model_id": f"loop_decomposition::pooled::{label}",
                    "subset": "pooled",
                    "term": "trace_z_task_context_spread",
                    "posterior_mean": beta,
                }
            )
    _, shapley = shapley_suppression(pd.DataFrame(rows))
    assert np.isclose(shapley["shapley_beta_change"].sum(), sum(contributions.values()))
    recovered = shapley.set_index("block")["shapley_beta_change"].to_dict()
    for block, value in contributions.items():
        assert np.isclose(recovered[block], value)


def test_restrict_to_literal_people_number_pairs():
    from analysis.semantic_ambiguity.cot_recurrence_mechanism import restrict_to_paired_traces

    traces = pd.DataFrame(
        {
            "trace_id": ["p1", "n1", "p2", "n3"],
            "set": ["people", "numbers", "people", "numbers"],
            "graph_key": ["g1", "g1", "g2", "g3"],
            "analysis_condition": ["c1", "c1", "c1", "c1"],
        }
    )
    paired, audit = restrict_to_paired_traces(traces)
    assert set(paired["trace_id"]) == {"p1", "n1"}
    assert audit.iloc[0]["retained_pairs"] == 1
    assert audit.iloc[0]["unpaired_traces_removed"] == 2
