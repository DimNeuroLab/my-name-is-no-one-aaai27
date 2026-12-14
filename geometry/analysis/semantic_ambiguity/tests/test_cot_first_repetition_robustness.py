from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.semantic_ambiguity.cot_first_repetition_robustness import (
    _fit_pair_logit,
    build_discordant_pair_table,
    item_bootstrap,
    leave_one_item_out,
    reconstruct_item_exposures,
)


def synthetic_traces(seed: int = 3, pairs: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    people_items = [f"people::p{i}" for i in range(12)]
    number_items = [f"numbers::n{i}" for i in range(42)]
    for pair in range(pairs):
        latent = rng.normal()
        sp = rng.normal() + 0.25
        sn = rng.normal()
        # Ensure enough discordance and a positive pair-difference spread effect.
        pp = 1 / (1 + np.exp(-(-0.2 + 0.8 * sp + 0.25 * latent)))
        pn = 1 / (1 + np.exp(-(-0.2 + 0.8 * sn + 0.25 * latent)))
        yp = float(rng.random() < pp)
        yn = float(rng.random() < pn)
        pi = people_items[pair % len(people_items)]
        ni = number_items[pair % len(number_items)]
        for set_name, outcome, spread, item in (
            ("people", yp, sp, pi),
            ("numbers", yn, sn, ni),
        ):
            rows.append({
                "trace_id": f"{pair}-{set_name}",
                "paired_trace_key": f"pair-{pair}",
                "set": set_name,
                "first_exact_repetition_any": outcome,
                "trace_z_task_context_spread": spread,
                "primary_item_key": item,
                "early_item_keys": item,
                "first_repetition_valid_analysis": 1,
            })
    return pd.DataFrame(rows)


def test_discordant_pair_equivalent_model_recovers_positive_spread():
    pairs, audit = build_discordant_pair_table(synthetic_traces())
    assert audit.iloc[0]["matched_complete_pairs"] == 240
    fit = _fit_pair_logit(pairs)
    assert fit["status"] == "ok"
    assert fit["beta__spread_delta_people_minus_numbers"] > 0


def test_item_bootstrap_and_leave_out_run():
    pairs, _ = build_discordant_pair_table(synthetic_traces())
    draws, summary = item_bootstrap(
        pairs, repetitions=40, seed=8, exposure_scheme="primary"
    )
    assert len(draws) == 40
    assert summary.iloc[0]["valid_repetitions"] >= 30
    loo = leave_one_item_out(pairs, scheme="primary")
    assert set(loo["omitted_set"]) == {"people", "numbers"}
    assert loo["leave_out_spread_beta"].notna().mean() > 0.9


def test_reconstruct_item_exposures_normalises_mixed_join_dtypes():
    traces = pd.DataFrame([{
        "trace_id": "t1",
        "set": "people",
        "graph_key": 17,
        "task_desc_id": 3,
    }])
    decisions = pd.DataFrame([{
        "set": "people",
        "graph_key": "17",
        "task_desc_id": "3",
        "decision_index": 0,
        "item": "Alice",
        "z_task_context_spread": 0.4,
    }])
    merged, audit = reconstruct_item_exposures(
        traces, decisions, early_decisions=3
    )
    assert merged.loc[0, "primary_item_key"] == "people::Alice"
    assert audit["matched_primary_item_rate"].iloc[0] == 1.0
    assert audit["join_dtype_normalisation"].str.contains("task_desc_id").all()
