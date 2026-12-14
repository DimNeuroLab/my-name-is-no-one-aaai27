#!/usr/bin/env python3
"""Fit the M1 outcome-mixture constructive countermodel.

The model applies generic outcome-level disturbances to stored Numeric-like
responses and asks whether their combination can approximate the broad
aggregate Numeric-to-Names dissociation without performing graph search.

The script computes four aggregate outcomes: reward over recorded responses,
reward conditional on a usable response, complete success, and no-usable-path
rate. It does not synthesize mistake depth or graph-difficulty correlations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


MODEL_SNAPSHOT = "gpt-4.1-2025-04-14"
STRATEGY = "CoTStrategy"
SERIALIZATION = "sorted_nodes_sorted_edges"



@dataclass(frozen=True)
class OutcomeConfig:
    """Probabilities controlling one outcome-level disturbance family."""

    uniform_noise: float = 0.0
    early_stop: float = 0.0
    no_path: float = 0.0
    branch_skip: float = 0.0


def stable_seed(*parts: object) -> int:
    """Return a deterministic 32-bit seed derived from arbitrary values."""

    payload = "|".join(map(str, parts)).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def condition_files(results_root: Path, naming: str) -> Iterable[Path]:
    base = (
        results_root
        / MODEL_SNAPSHOT
        / STRATEGY
        / naming
        / SERIALIZATION
        / "ids"
    )
    paths = sorted(base.glob("*/path_analysis_results.csv"), key=lambda p: int(p.parent.name))
    if not paths:
        raise FileNotFoundError(
            f"No path-analysis tables found under {base}. "
            "Pass --results-root pointing to the directory that contains "
            f"{MODEL_SNAPSHOT}/."
        )
    return paths


def load_condition(results_root: Path, naming: str, representation: str) -> pd.DataFrame:
    """Load one GPT-4.1 condition from the canonical path-analysis tables."""

    parts: list[pd.DataFrame] = []
    required = {
        "TrialID",
        "percentage_total_rewards_collected_in_valid_segment",
        "task_completed_successfully",
        "invalid_path_format",
        "valid_path_length",
        "depth_id",
        "grid_size",
    }

    for path in condition_files(results_root, naming):
        source = pd.read_csv(path)
        missing = required.difference(source.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")

        reward = pd.to_numeric(
            source["percentage_total_rewards_collected_in_valid_segment"],
            errors="coerce",
        ) / 100.0
        if reward.isna().any():
            raise ValueError(f"{path} contains nonnumeric reward values")

        parts.append(
            pd.DataFrame(
                {
                    "trial_id": source["TrialID"].astype(str),
                    "prompt_id": int(path.parent.name),
                    "representation": representation,
                    "reward": reward.clip(0.0, 1.0),
                    "success": source["task_completed_successfully"]
                    .fillna(False)
                    .astype(bool)
                    .astype(float),
                    "no_path": source["invalid_path_format"]
                    .fillna(True)
                    .astype(bool)
                    .astype(float),
                    "valid_prefix_length": pd.to_numeric(
                        source["valid_path_length"], errors="coerce"
                    ).fillna(0.0),
                    "depth_id": pd.to_numeric(source["depth_id"], errors="coerce")
                    .fillna(-1)
                    .astype(int),
                    "grid_size": source["grid_size"].astype(str),
                }
            )
        )

    return pd.concat(parts, ignore_index=True)


def load_empirical_runs(results_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    numeric = load_condition(results_root, "random_naming", "numeric")
    names = load_condition(results_root, "names_naming", "names")
    return numeric, names


def aggregate(frame: pd.DataFrame) -> dict[str, float | int]:
    if frame.empty:
        raise ValueError("Cannot aggregate an empty table")
    usable = frame.loc[frame["no_path"] < 0.5]
    return {
        "reward_all": float(frame["reward"].mean()),
        "reward_completed": float(usable["reward"].mean()) if len(usable) else 0.0,
        "success": float(frame["success"].mean()),
        "no_path": float(frame["no_path"].mean()),
        "n_recorded": int(len(frame)),
        "n_usable": int(len(usable)),
    }


def transform_outcomes(
    numeric: pd.DataFrame,
    config: OutcomeConfig,
    *,
    seed: int,
) -> pd.DataFrame:
    """Apply generic disturbances to Numeric outcomes without graph search."""

    rng = np.random.default_rng(seed)
    result = numeric.copy()
    n = len(result)

    no_path = rng.random(n) < config.no_path
    uniform = rng.random(n) < config.uniform_noise
    stopped = rng.random(n) < config.early_stop

    depth = np.maximum(1.0, result["depth_id"].to_numpy(dtype=float))
    omission_probability = np.clip(
        config.branch_skip * depth / max(1.0, float(depth.max())),
        0.0,
        1.0,
    )
    omitted = rng.random(n) < omission_probability

    original_reward = result["reward"].to_numpy(dtype=float)
    reward = original_reward.copy()
    reward[uniform] *= rng.uniform(0.0, 1.0, int(uniform.sum()))
    reward[stopped] *= rng.beta(2.0, 3.0, int(stopped.sum()))
    reward[omitted] *= rng.beta(3.0, 2.0, int(omitted.sum()))
    reward[no_path] = 0.0

    result["reward"] = reward
    result["no_path"] = no_path.astype(float)
    result["success"] = ((reward >= 1.0 - 1e-12) & ~no_path).astype(float)
    result["disturbance_uniform_noise"] = uniform.astype(int)
    result["disturbance_premature_stopping"] = stopped.astype(int)
    result["disturbance_branch_omission"] = omitted.astype(int)
    result["disturbance_no_path"] = no_path.astype(int)
    return result


def sample_config(family: str, rng: np.random.Generator) -> OutcomeConfig:
    if family == "uniform_noise":
        return OutcomeConfig(uniform_noise=float(rng.uniform(0.0, 0.60)))
    if family == "early_stop":
        return OutcomeConfig(early_stop=float(rng.uniform(0.0, 0.60)))
    if family == "no_path":
        return OutcomeConfig(no_path=float(rng.uniform(0.0, 0.25)))
    if family == "branch_skip":
        return OutcomeConfig(branch_skip=float(rng.uniform(0.0, 0.60)))
    if family == "combined":
        return OutcomeConfig(
            uniform_noise=float(rng.uniform(0.0, 0.35)),
            early_stop=float(rng.uniform(0.0, 0.35)),
            no_path=float(rng.uniform(0.0, 0.20)),
            branch_skip=float(rng.uniform(0.0, 0.35)),
        )
    raise ValueError(f"Unknown family: {family}")


def objective(metrics: dict[str, float | int], target: dict[str, float | int]) -> float:
    """Weighted four-outcome discrepancy used for model selection."""

    return float(
        3.0 * ((float(metrics["reward_all"]) - float(target["reward_all"])) / 0.05) ** 2
        + 2.0
        * ((float(metrics["reward_completed"]) - float(target["reward_completed"])) / 0.05)
        ** 2
        + 2.0 * ((float(metrics["success"]) - float(target["success"])) / 0.05) ** 2
        + 3.0 * ((float(metrics["no_path"]) - float(target["no_path"])) / 0.05) ** 2
    )


def fit_family(
    numeric: pd.DataFrame,
    target: dict[str, float | int],
    *,
    family: str,
    iterations: int,
    seed: int,
) -> tuple[OutcomeConfig, pd.DataFrame, dict[str, float | int], pd.DataFrame]:
    if iterations < 1:
        raise ValueError("--iterations must be at least 1")

    search_rng = np.random.default_rng(seed)
    records: list[dict[str, float | int]] = []
    best_score = float("inf")
    best_config: OutcomeConfig | None = None
    best_frame: pd.DataFrame | None = None
    best_metrics: dict[str, float | int] | None = None

    for iteration in range(iterations):
        config = sample_config(family, search_rng)
        simulated = transform_outcomes(
            numeric,
            config,
            seed=stable_seed(seed, family, iteration),
        )
        metrics = aggregate(simulated)
        score = objective(metrics, target)
        records.append(
            {
                "iteration": iteration,
                "objective": score,
                **asdict(config),
                **metrics,
            }
        )
        if score < best_score:
            best_score = score
            best_config = config
            best_frame = simulated
            best_metrics = metrics

    assert best_config is not None and best_frame is not None and best_metrics is not None
    history = pd.DataFrame(records).sort_values("objective", ignore_index=True)
    return best_config, best_frame, best_metrics, history



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit the M1 outcome-mixture countermodel."
    )
    parser.add_argument(
        "--results-root",
        required=True,
        type=Path,
        help=(
            "Directory containing gpt-4.1-2025-04-14/CoTStrategy/... "
            "path_analysis_results.csv files."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("m1_results"))
    parser.add_argument("--iterations", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--save-search-history",
        action="store_true",
        help="Save every random-search candidate; omitted by default.",
    )
    parser.add_argument(
        "--save-trial-simulations",
        action="store_true",
        help="Save the best run-level simulated table for each family.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    numeric, names = load_empirical_runs(args.results_root)
    observed = {"numeric": aggregate(numeric), "names": aggregate(names)}
    target = observed["names"]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "observed_targets.json", observed)

    rows: list[dict[str, float | int | str]] = []
    families = (
        "uniform_noise",
        "early_stop",
        "no_path",
        "branch_skip",
        "combined",
    )

    for family in families:
        config, simulated, metrics, history = fit_family(
            numeric,
            target,
            family=family,
            iterations=args.iterations,
            seed=args.seed,
        )
        family_dir = args.output_dir / family
        family_dir.mkdir(parents=True, exist_ok=True)
        write_json(family_dir / "best_parameters.json", asdict(config))
        write_json(
            family_dir / "summary.json",
            {
                "family": family,
                "seed": args.seed,
                "iterations": args.iterations,
                "objective": objective(metrics, target),
                **metrics,
            },
        )
        if args.save_search_history:
            history.to_csv(family_dir / "search_history.csv", index=False)
        if args.save_trial_simulations:
            simulated.to_csv(family_dir / "simulations.csv", index=False)
        rows.append(
            {
                "family": family,
                "objective": objective(metrics, target),
                **metrics,
                **{f"param_{key}": value for key, value in asdict(config).items()},
            }
        )

    comparison = pd.DataFrame(rows).sort_values("objective", ignore_index=True)
    comparison.to_csv(args.output_dir / "model_comparison.csv", index=False)


    run_manifest = {
        "model": "M1 outcome-mixture constructive countermodel",
        "model_snapshot": MODEL_SNAPSHOT,
        "strategy": STRATEGY,
        "serialization": SERIALIZATION,
        "seed": args.seed,
        "iterations_per_family": args.iterations,
        "numeric_rows": len(numeric),
        "names_rows": len(names),
        "supported_claim": (
            "Generic outcome-level disturbances can approximately reproduce the broad "
            "aggregate Numeric-to-Names dissociation without performing graph search."
        ),
        "scope": (
            "The model is defined over four aggregate outcomes and does not model "
            "mistake depth or graph-difficulty correlations."
        ),
    }
    write_json(args.output_dir / "run_manifest.json", run_manifest)

    print(comparison.to_string(index=False))
    print(f"\nOutputs written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
