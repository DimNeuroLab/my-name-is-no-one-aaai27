from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.semantic_ambiguity.pooled_interaction_inference import (
    DEFAULT_CANDIDATES,
    _input_restriction_audit,
    _materialise_interactions,
    _permute_item_vectors_within_set,
)


def _frame() -> pd.DataFrame:
    rows = []
    for semantic_set, naming in (("people", "names_naming"), ("numbers", "random_naming")):
        for item_index in range(4):
            values = {candidate: float(item_index + 10 * (semantic_set == "people") + j / 10)
                      for j, candidate in enumerate(DEFAULT_CANDIDATES)}
            for condition in ("c0", "c1"):
                rows.append({
                    "set": semantic_set,
                    "item": f"{semantic_set}_{item_index}",
                    "item_key": f"{semantic_set}::{semantic_set}_{item_index}",
                    "analysis_condition": condition,
                    "graph_description_order": "sorted_nodes_sorted_edges",
                    "graph_naming": naming,
                    **values,
                })
    return _materialise_interactions(pd.DataFrame(rows), DEFAULT_CANDIDATES)


def test_input_restrictions_pass_for_sorted_paired_sample() -> None:
    audit, failures = _input_restriction_audit(_frame())
    assert not failures
    assert audit["passed"].all()


def test_vector_permutation_preserves_joint_vectors_within_set() -> None:
    frame = _frame()
    permuted, assignments = _permute_item_vectors_within_set(frame, DEFAULT_CANDIDATES, seed=7)
    assert len(assignments) == 8
    for semantic_set in ("people", "numbers"):
        original_vectors = (
            frame[frame["set"].eq(semantic_set)]
            .groupby("item_key")[list(DEFAULT_CANDIDATES)]
            .first()
            .sort_values(list(DEFAULT_CANDIDATES))
            .to_numpy()
        )
        permuted_vectors = (
            permuted[permuted["set"].eq(semantic_set)]
            .groupby("item_key")[list(DEFAULT_CANDIDATES)]
            .first()
            .sort_values(list(DEFAULT_CANDIDATES))
            .to_numpy()
        )
        np.testing.assert_allclose(original_vectors, permuted_vectors)


def test_people_interactions_are_zero_for_numbers() -> None:
    frame = _frame()
    for candidate in DEFAULT_CANDIDATES:
        interaction = f"{candidate}__x_people"
        assert np.allclose(frame.loc[frame["set"].eq("numbers"), interaction], 0.0)
        np.testing.assert_allclose(
            frame.loc[frame["set"].eq("people"), interaction],
            frame.loc[frame["set"].eq("people"), candidate],
        )


def test_permutation_checkpoint_replaces_same_id_atomically(tmp_path) -> None:
    from analysis.semantic_ambiguity.pooled_interaction_inference import (
        _merge_permutation_checkpoint,
    )

    path = tmp_path / "pooled_permutation_statistics.csv"
    frame = pd.DataFrame()
    frame = _merge_permutation_checkpoint(
        frame,
        {"permutation_id": 3, "status": "worker_error", "value": 1.0},
        path,
    )
    frame = _merge_permutation_checkpoint(
        frame,
        {"permutation_id": 3, "status": "ok", "value": 2.0},
        path,
    )
    frame = _merge_permutation_checkpoint(
        frame,
        {"permutation_id": 1, "status": "ok", "value": 4.0},
        path,
    )

    saved = pd.read_csv(path)
    assert saved["permutation_id"].tolist() == [1, 3]
    assert saved.loc[saved["permutation_id"].eq(3), "status"].item() == "ok"
    assert saved.loc[saved["permutation_id"].eq(3), "value"].item() == 2.0
    assert not list(tmp_path.glob(".*.tmp.*"))
