from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .actual_performance import (
    analyse_actual_geometry_performance,
    filter_actual_performance_conditions,
)
from .multiple_hypotheses import analyse_multiple_hypotheses, candidate_feature_inventory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combine actual ThinkAhead performance analyses across naming conditions."
    )
    parser.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--run-labels", nargs="+")
    parser.add_argument("--permutations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--jobs", type=int, default=1,
        help="Parallel worker count for permutation tests; use -1 for all CPU cores.",
    )
    parser.add_argument(
        "--legacy-permutations", type=int, default=0,
        help="Permutation count for legacy shift/spread outputs; default 0 avoids duplicate work.",
    )
    parser.add_argument("--models", help="Comma-separated exact model identifiers to retain.")
    parser.add_argument("--strategies", help="Comma-separated exact planning strategies to retain.")
    parser.add_argument("--graph-description-orders", help="Comma-separated graph-description orders to retain.")
    parser.add_argument("--output-formats", help="Comma-separated output formats to retain.")
    parser.add_argument("--task-desc-ids", help="Comma-separated task-description identifiers to retain.")
    parser.add_argument(
        "--graph-namings",
        help=(
            "Comma-separated graph naming schemes to retain. For the primary "
            "people-vs-numbers comparison use names_naming,random_naming."
        ),
    )
    parser.add_argument("--grid-sizes", help="Comma-separated exact grid dimensions to retain.")
    parser.add_argument("--depth-ids", help="Comma-separated exact depth/difficulty IDs to retain.")
    parser.add_argument(
        "--match-grid-depth",
        action="store_true",
        help=(
            "Require shared conditions at exact performance_condition × grid_size × "
            "depth_id strata. Input runs must have been produced with "
            "--stratify-grid-depth."
        ),
    )
    parser.add_argument(
        "--require-shared-conditions",
        action="store_true",
        help=(
            "Keep only exact model/strategy/order/output/task-description conditions "
            "observed in every set listed by --shared-sets."
        ),
    )
    parser.add_argument(
        "--shared-sets",
        default="people,numbers",
        help="Comma-separated semantic sets that must share each retained condition.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    labels = args.run_labels or [path.name for path in args.run_dirs]
    if len(labels) != len(args.run_dirs):
        raise ValueError("--run-labels must have the same length as --run-dirs.")
    frames = []
    for directory, label in zip(args.run_dirs, labels):
        path = directory.expanduser() / "actual_thinkahead_item_condition_performance.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing actual performance file: {path}")
        frame = pd.read_csv(path, low_memory=False)
        frame.insert(0, "source_run", label)
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True, sort=False)
    # The same source result may be discovered by more than one geometry run. Keep
    # a single item-condition row when that happens.
    dedupe = [
        column for column in (
            "set", "item", "graph_naming", "performance_condition",
            "grid_size", "depth_id", "source_run"
        ) if column in combined
    ]
    combined = combined.drop_duplicates(dedupe).reset_index(drop=True)
    combined, condition_coverage = filter_actual_performance_conditions(
        combined,
        models=args.models,
        strategies=args.strategies,
        graph_description_orders=args.graph_description_orders,
        output_formats=args.output_formats,
        task_desc_ids=args.task_desc_ids,
        graph_namings=args.graph_namings,
        grid_sizes=args.grid_sizes,
        depth_ids=args.depth_ids,
        require_shared_conditions=args.require_shared_conditions,
        shared_sets=args.shared_sets,
        match_grid_depth=args.match_grid_depth,
    )
    if combined.empty:
        raise ValueError(
            "No behavioural rows remain after condition matching. "
            "Check the requested model, strategy, and shared-condition filters."
        )
    coefficients, models, correlations, summary = analyse_actual_geometry_performance(
        combined,
        fixed_effect_columns=("set", "analysis_condition"),
        cluster_column="item_key",
        permutations=args.legacy_permutations,
        seed=args.seed,
    )
    hypothesis_coefficients, hypothesis_models, hypothesis_correlations, hypothesis_ranking = (
        analyse_multiple_hypotheses(
            combined,
            fixed_effect_columns=("set", "analysis_condition"),
            cluster_column="item_key",
            permutations=args.permutations,
            seed=args.seed,
            jobs=args.jobs,
        )
    )
    feature_inventory = candidate_feature_inventory(combined)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_dir / "combined_actual_thinkahead_item_condition_performance.csv", index=False)
    if not condition_coverage.empty:
        condition_coverage.to_csv(
            output_dir / "combined_actual_thinkahead_condition_coverage.csv", index=False
        )
    if not coefficients.empty:
        coefficients.to_csv(output_dir / "combined_actual_thinkahead_geometry_regression.csv", index=False)
    if not models.empty:
        models.to_csv(output_dir / "combined_actual_thinkahead_geometry_models.csv", index=False)
    if not correlations.empty:
        correlations.to_csv(output_dir / "combined_actual_thinkahead_geometry_correlations.csv", index=False)
    if not summary.empty:
        summary.to_csv(output_dir / "combined_actual_thinkahead_set_summary.csv", index=False)
    if not hypothesis_coefficients.empty:
        hypothesis_coefficients.to_csv(
            output_dir / "combined_actual_thinkahead_hypothesis_regression.csv", index=False
        )
    if not hypothesis_models.empty:
        hypothesis_models.to_csv(
            output_dir / "combined_actual_thinkahead_hypothesis_models.csv", index=False
        )
    if not hypothesis_correlations.empty:
        hypothesis_correlations.to_csv(
            output_dir / "combined_actual_thinkahead_hypothesis_correlations.csv", index=False
        )
    if not hypothesis_ranking.empty:
        hypothesis_ranking.to_csv(
            output_dir / "combined_actual_thinkahead_hypothesis_ranking.csv", index=False
        )
    if not feature_inventory.empty:
        feature_inventory.to_csv(
            output_dir / "combined_actual_thinkahead_candidate_feature_inventory.csv", index=False
        )
    (output_dir / "combined_actual_thinkahead_metadata.json").write_text(
        json.dumps({
            "run_dirs": [str(path.expanduser()) for path in args.run_dirs],
            "run_labels": labels,
            "permutations": args.permutations,
            "legacy_permutations": args.legacy_permutations,
            "parallel_jobs": args.jobs,
            "seed": args.seed,
            "condition_filters": {
                "models": args.models,
                "strategies": args.strategies,
                "graph_description_orders": args.graph_description_orders,
                "output_formats": args.output_formats,
                "task_desc_ids": args.task_desc_ids,
                "graph_namings": args.graph_namings,
                "grid_sizes": args.grid_sizes,
                "depth_ids": args.depth_ids,
                "match_grid_depth": bool(args.match_grid_depth),
                "require_shared_conditions": bool(args.require_shared_conditions),
                "shared_sets": args.shared_sets,
            },
            "primary_outcome": "planning_decision_accuracy",
        }, indent=2),
        encoding="utf-8",
    )
    primary = models[
        models["outcome"].eq("planning_decision_accuracy")
        & models["model"].isin([
            "shift_spread_interaction_controls",
            "relative_shift_controls",
        ])
    ] if not models.empty else pd.DataFrame()
    print("[actual-performance] Retained condition filters:")
    print({
        "models": args.models,
        "strategies": args.strategies,
        "graph_namings": args.graph_namings,
        "match_grid_depth": args.match_grid_depth,
        "require_shared_conditions": args.require_shared_conditions,
        "shared_sets": args.shared_sets,
        "n_conditions": int(combined["analysis_condition"].nunique()),
    })
    print("[actual-performance] Combined set inventory:")
    print(summary.to_string(index=False) if not summary.empty else "No summary rows.")
    if not primary.empty:
        print("[actual-performance] Combined primary models:")
        print(primary[[
            "model", "n_rows", "n_items", "r_squared", "delta_r_squared",
            "geometry_permutation_p", "covariance_type",
        ]].to_string(index=False))
    if not hypothesis_ranking.empty:
        print("[actual-performance] Multiple-hypothesis ranking:")
        print(hypothesis_ranking[[
            "hypothesis_id", "hypothesis_name", "family",
            "delta_r_squared", "permutation_p", "fdr_q",
        ]].head(15).to_string(index=False))
    print(f"[actual-performance] Combined results written to {output_dir}")


if __name__ == "__main__":
    main()
