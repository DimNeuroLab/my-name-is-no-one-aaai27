#!/usr/bin/env python3
"""Build compact tables from the bundled path-analysis files."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

MODELS = [
    "gpt-4.1-2025-04-14",
    "gpt-4o-2024-08-06",
    "llama3",
    "llama4",
    "o3-2025-04-16",
    "gpt-5-mini-2025-08-07",
]
STANDARD = set(MODELS[:4])
NAMING_LABELS = {
    "random_naming": "Numeric",
    "names_naming": "Names",
    "optimal_naming": "Solution-aligned identifiers",
}
ORDER_LABELS = {
    "sorted_nodes_sorted_edges": "identifier-sorted rows / identifier-sorted neighbors",
    "sorted_nodes_optimal_ordered_edges": "identifier-sorted rows / solution-aligned neighbors",
    "optimal_ordered_nodes_sorted_edges": "solution-aligned rows / identifier-sorted neighbors",
    "optimal_ordered_nodes_optimal_ordered_edges": "solution-aligned rows / solution-aligned neighbors",
}


def load_one(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["reward"] = pd.to_numeric(
        frame["percentage_total_rewards_collected_in_valid_segment"], errors="coerce"
    ) / 100.0
    frame["success"] = frame["task_completed_successfully"].astype(float)
    return frame


def locate(root: Path, model: str, strategy: str, naming: str, order: str, task: str) -> Path:
    path = root / model / strategy / naming / order / "ids" / task / "path_analysis_results.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=Path("core_benchmark/benchmark_results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    root = args.results_root.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # The twelve-cell GPT-4.1 CoT factorial uses prompt variant 1, one run per graph.
    rows = []
    for naming in ("random_naming", "names_naming", "optimal_naming"):
        for order in ORDER_LABELS:
            frame = load_one(locate(root, MODELS[0], "CoTStrategy", naming, order, "1"))
            rows.append({
                "naming": naming,
                "naming_label": NAMING_LABELS[naming],
                "order": order,
                "order_label": ORDER_LABELS[order],
                "recorded_calls": len(frame),
                "reward_mean": frame["reward"].mean(),
                "complete_success": frame["success"].mean(),
            })
    factorial = pd.DataFrame(rows)
    factorial.to_csv(out / "factorial_12_cells.csv", index=False)

    # Neutral contrast by standard model configuration, prompt variant 1.
    rows = []
    for model in MODELS[:4]:
        for strategy in ("PredictStrategy", "CoTStrategy"):
            pair = {}
            for naming in ("random_naming", "names_naming"):
                frame = load_one(locate(root, model, strategy, naming, "sorted_nodes_sorted_edges", "1"))
                pair[naming] = frame
            rows.append({
                "model": model,
                "strategy": strategy,
                "numeric_calls": len(pair["random_naming"]),
                "names_calls": len(pair["names_naming"]),
                "numeric_reward": pair["random_naming"]["reward"].mean(),
                "names_reward": pair["names_naming"]["reward"].mean(),
                "names_minus_numeric_pp": 100 * (
                    pair["names_naming"]["reward"].mean() - pair["random_naming"]["reward"].mean()
                ),
                "numeric_success": pair["random_naming"]["success"].mean(),
                "names_success": pair["names_naming"]["success"].mean(),
            })
    pd.DataFrame(rows).to_csv(out / "neutral_contrast_standard_models.csv", index=False)

    # Reasoning-specialized models, same neutral cell.
    rows = []
    for model in MODELS[4:]:
        pair = {}
        for naming in ("random_naming", "names_naming"):
            pair[naming] = load_one(
                locate(root, model, "PredictStrategy", naming, "sorted_nodes_sorted_edges", "1")
            )
        rows.append({
            "model": model,
            "numeric_calls": len(pair["random_naming"]),
            "names_calls": len(pair["names_naming"]),
            "numeric_reward": pair["random_naming"]["reward"].mean(),
            "names_reward": pair["names_naming"]["reward"].mean(),
            "names_minus_numeric_pp": 100 * (
                pair["names_naming"]["reward"].mean() - pair["random_naming"]["reward"].mean()
            ),
            "numeric_success": pair["random_naming"]["success"].mean(),
            "names_success": pair["names_naming"]["success"].mean(),
        })
    pd.DataFrame(rows).to_csv(out / "neutral_contrast_reasoning_models.csv", index=False)

    # High-powered Numeric--Names call accounting: ten prompt variants x 90 graphs.
    rows = []
    for naming in ("random_naming", "names_naming"):
        recorded = 0
        usable = 0
        rewards = []
        usable_rewards = []
        successes = []
        for task in map(str, range(10)):
            frame = load_one(locate(root, MODELS[0], "CoTStrategy", naming, "sorted_nodes_sorted_edges", task))
            recorded += len(frame)
            invalid = frame.get("invalid_path_format", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
            usable += int((~invalid).sum())
            rewards.extend(frame["reward"].tolist())
            usable_rewards.extend(frame.loc[~invalid, "reward"].tolist())
            successes.extend(frame["success"].tolist())
        rows.append({
            "representation": NAMING_LABELS[naming],
            "intended_calls": 900,
            "recorded_calls": recorded,
            "absent_calls": 900 - recorded,
            "usable_path_calls": usable,
            "without_usable_path": recorded - usable,
            "reward_mean": pd.Series(rewards).mean(),
            "usable_path_reward_mean": pd.Series(usable_rewards).mean(),
            "complete_success": pd.Series(successes).mean(),
        })
    pd.DataFrame(rows).to_csv(out / "high_powered_call_accounting.csv", index=False)

    print(f"Wrote tables to {out}")


if __name__ == "__main__":
    main()
