from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.semantic_ambiguity.agnostic_representation_selection import (
    _discover_candidates,
    _outer_splits,
    _summarise_variable_drop,
)


def _frame() -> pd.DataFrame:
    rows = []
    for semantic_set, n_items in (("people", 3), ("numbers", 5)):
        for item_index in range(n_items):
            item = f"{semantic_set}_{item_index}"
            for condition in ("c0", "c1"):
                for decision in range(2):
                    rows.append({
                        "set": semantic_set,
                        "item": item,
                        "item_key": f"{semantic_set}::{item}",
                        "graph_key": f"g{decision}",
                        "analysis_condition": condition,
                        "planning_decision_correct": (item_index + decision) % 2,
                        "z_task_context_spread": float(item_index),
                        "z_energy_distance": float(item_index) * 0.5,
                        "z_input_context_words": float(item_index + (condition == "c1")),
                        "z_prior_path_repetition_count": float(decision),
                        "z_external_sentence_canonical_item": float(item_index),
                        "z_spread_gap": float(item_index),
                        "z_origin_degree": float(decision),
                    })
    return pd.DataFrame(rows)


def test_candidate_scopes_separate_levels_and_exclusions() -> None:
    audit, scopes = _discover_candidates(_frame(), min_coverage=0.9)
    assert "z_task_context_spread" in scopes["representation_only"]
    assert "z_energy_distance" in scopes["representation_only"]
    assert "z_input_context_words" not in scopes["representation_only"]
    assert "z_input_context_words" in scopes["predecision_all"]
    assert "z_prior_path_repetition_count" not in scopes["predecision_all"]
    assert "z_prior_path_repetition_count" in scopes["all_previous_dimensions"]
    excluded = audit.set_index("column")
    assert excluded.loc["z_external_sentence_canonical_item", "status"] == "excluded"
    assert excluded.loc["z_spread_gap", "status"] == "excluded"
    assert excluded.loc["z_origin_degree", "status"] == "structural_control"


def test_outer_splits_hold_out_items_without_leakage() -> None:
    data = _frame()
    people = _outer_splits(data, "people", folds=99, seed=42)
    assert len(people) == 3
    for train, test in people:
        assert len(test) == 1
        assert not (set(train) & set(test))
    pooled = _outer_splits(data, "pooled", folds=3, seed=42)
    all_test = set()
    for train, test in pooled:
        assert not (set(train) & set(test))
        all_test.update(test)
        test_sets = {item.split("::", 1)[0] for item in test}
        assert test_sets == {"people", "numbers"}
    assert all_test == set(data["item_key"].unique())


def test_variable_drop_summary_uses_item_weighted_fold_average() -> None:
    frame = pd.DataFrame([
        {
            "subset": "pooled", "scope": "representation_only", "fold": 0,
            "candidate": "z_a", "family": "f", "test_items": 1,
            "test_weight_sum": 1.0, "delta_log_loss_when_dropped": 0.1,
            "delta_brier_when_dropped": 0.01, "delta_accuracy_when_dropped": 0.0,
            "delta_auc_when_dropped": -0.02,
        },
        {
            "subset": "pooled", "scope": "representation_only", "fold": 1,
            "candidate": "z_a", "family": "f", "test_items": 3,
            "test_weight_sum": 3.0, "delta_log_loss_when_dropped": 0.3,
            "delta_brier_when_dropped": 0.03, "delta_accuracy_when_dropped": 0.0,
            "delta_auc_when_dropped": -0.04,
        },
    ])
    result = _summarise_variable_drop(frame).iloc[0]
    assert np.isclose(result["delta_log_loss_when_dropped"], 0.25)
    assert np.isclose(result["delta_brier_when_dropped"], 0.025)
    assert result["fraction_folds_log_loss_worse_when_dropped"] == 1.0
