import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

# Ensure project root is on path when running directly
if __name__ == "__main__":
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from experiment.agent.search_algorithms import astar, bfs, greedy
from experiment.experiment_utils import ExperimentVariation, GraphNaming
from experiment.task.analysis.analysis_runner import run_analysis
from experiment.task.task import Task
from experiment.task.thinkahead_maps.map import Map


MODEL = "search_algorithms"
DEFAULT_BUDGET = 15_000
DEFAULT_MAX_BUDGET = 1_000_000

ALGORITHMS = [
    ("bfs", bfs),
    ("gbfs_farthest", greedy),
    ("astar_farthest", astar),
]


def load_trial_ids(trials_file: str = "experiment/task/thinkahead_maps/maps_main_exp.txt") -> list[str]:
    with open(trials_file, "r", encoding="utf-8") as f:
        return f.read().split()


def load_map(trial_id: str) -> Map:
    map_path = os.path.join(
        "experiment",
        "task",
        "thinkahead_maps",
        "exp_maps",
        GraphNaming.ORIGINAL_NAMING.value,
        f"{trial_id}.json",
    )
    with open(map_path, "r", encoding="utf-8") as f:
        raw_map_data = json.load(f)
    return Map.from_json(raw_map_data)


def evaluate_single_trial(
    trial_id: str,
    algo_name: str,
    search_func,
    budget: int,
    max_budget: int = DEFAULT_MAX_BUDGET,
) -> dict:
    map_obj = load_map(trial_id)

    cur_budget = budget
    last_result = None
    # Exponential backoff retry until success or hard cap
    while True:
        search_result = search_func(map_obj, max_exp=cur_budget, return_result=True)
        last_result = search_result
        if search_result.success:
            break
        if cur_budget >= max_budget:
            break
        # increase budget and retry
        cur_budget = min(max_budget, cur_budget * 2)
        print(f"[WARN] {algo_name} failed at budget {search_result.max_exp}; retrying with budget {cur_budget} for trial {trial_id}")

    analyzer = Task(
        trial_id,
        graph_naming=GraphNaming.ORIGINAL_NAMING,
    ).analyzer

    perf_metrics = analyzer.analyze_path(last_result.path, simple=True)

    return {
        # compatible core fields for path analysis tooling
        "path": str(last_result.path),
        "trialID": trial_id,
        "model": MODEL,
        "strategy": algo_name,
        "task_desc_id": 0,
        "run": 0,
        "grid_size": trial_id[:4],
        # search diagnostics
        "budget_requested": budget,
        "budget_used": last_result.max_exp,
        "algorithm": last_result.algorithm,
        "search_success": int(last_result.success),
        "terminated_reason": last_result.terminated_reason,
        "expansions": last_result.expansions,
        "generated_states": last_result.generated_states,
        "unique_states": last_result.unique_states,
        "max_frontier_size": last_result.max_frontier_size,
        "elapsed_seconds": last_result.elapsed_seconds,
        "path_length": last_result.path_length,
        "rewards_collected": last_result.rewards_collected,
        "rewards_total": last_result.rewards_total,
        # performance labels
        "task_completed_successfully": int(bool(perf_metrics.task_completed_successfully)),
        "percentage_total_rewards_collected_in_valid_segment": perf_metrics.percentage_total_rewards_collected_in_valid_segment,
        "valid_path_length": perf_metrics.valid_path_length,
        "label": str(perf_metrics.label),
    }


def run_search_algorithms(
    budget: int = DEFAULT_BUDGET,
    run_analysis_files: bool = True,
    trials_file: str = "experiment/task/thinkahead_maps/maps_main_exp.txt",
) -> pd.DataFrame:
    trial_ids = load_trial_ids(trials_file)
    print(f"Running {len(trial_ids)} maps with expansion budget={budget}")

    rows = []
    for trial_id in tqdm(trial_ids, total=len(trial_ids), desc="Trials"):
        for algo_name, search_func in ALGORITHMS:
            rows.append(
                evaluate_single_trial(
                    trial_id=trial_id,
                    algo_name=algo_name,
                    search_func=search_func,
                    budget=budget,
                )
            )

    results_df = pd.DataFrame(rows)

    base_dir = Path("results") / MODEL
    all_dir = base_dir / "all_algorithms"
    all_dir.mkdir(parents=True, exist_ok=True)

    all_results_path = all_dir / "results.csv"
    results_df.to_csv(all_results_path, index=False)
    print(f"[INFO] Saved combined search results to {all_results_path}")

    # Save one file per algorithm (same structure style as random agent strategy folders)
    for algo_name, _ in ALGORITHMS:
        algo_dir = base_dir / algo_name
        algo_dir.mkdir(parents=True, exist_ok=True)

        algo_df = results_df[results_df["strategy"] == algo_name].copy()
        algo_results_path = algo_dir / "results.csv"
        algo_df.to_csv(algo_results_path, index=False)
        print(f"[INFO] Saved {algo_name} results to {algo_results_path}")

        if run_analysis_files:
            variation = ExperimentVariation(
                model=MODEL,
                graph_naming=GraphNaming.ORIGINAL_NAMING,
                results_path=str(algo_results_path.resolve()),
            )
            run_analysis(variation)

    summary_df = (
        results_df.groupby("strategy", as_index=False)
        .agg(
            n_trials=("trialID", "count"),
            search_success_rate=("search_success", "mean"),
            mean_rewards_pct=("percentage_total_rewards_collected_in_valid_segment", "mean"),
            mean_expansions=("expansions", "mean"),
            mean_generated_states=("generated_states", "mean"),
            mean_max_frontier=("max_frontier_size", "mean"),
            mean_elapsed_seconds=("elapsed_seconds", "mean"),
        )
        .sort_values("mean_rewards_pct", ascending=False)
    )

    summary_path = all_dir / "summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"[INFO] Saved summary to {summary_path}")

    return results_df


if __name__ == "__main__":
    run_search_algorithms()
