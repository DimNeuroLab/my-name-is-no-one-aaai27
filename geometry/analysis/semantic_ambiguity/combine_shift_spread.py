from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .metrics import analyse_shift_spread_performance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Combine item-level shift–spread transfer results from multiple task-base runs "
            "and fit repeated-item regressions with set and run fixed effects."
        )
    )
    parser.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--run-labels",
        nargs="+",
        help="Optional labels corresponding one-to-one with --run-dirs.",
    )
    parser.add_argument("--representation", default="sentence")
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _read_runs(
    run_dirs: list[Path],
    run_labels: list[str] | None,
    representation: str,
) -> pd.DataFrame:
    if run_labels is not None and len(run_labels) != len(run_dirs):
        raise ValueError("--run-labels must contain exactly one label per --run-dirs entry")
    frames: list[pd.DataFrame] = []
    for index, run_dir in enumerate(run_dirs):
        path = run_dir / f"item_shift_spread_transfer_{representation}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Rerun the v7 semantic-ambiguity analysis for this directory first."
            )
        frame = pd.read_csv(path, low_memory=False)
        if "representation" in frame:
            frame = frame[frame["representation"].astype(str).eq(representation)].copy()
        label = run_labels[index] if run_labels is not None else run_dir.name
        frame["run_id"] = str(label)
        frame["source_run_dir"] = str(run_dir.resolve())
        if "item_key" not in frame:
            frame["item_key"] = frame["set"].astype(str) + "::" + frame["item"].astype(str)
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    combined = _read_runs(args.run_dirs, args.run_labels, args.representation)
    if combined.empty:
        raise RuntimeError("No item-level results were loaded")

    coefficients, models, correlations, set_summary = analyse_shift_spread_performance(
        combined,
        fixed_effect_columns=("set", "run_id"),
        cluster_column="item_key",
        permutations=args.permutations,
        seed=args.seed,
    )
    if "representation" in combined:
        combined["representation"] = args.representation
    else:
        combined.insert(0, "representation", args.representation)
    for frame in (coefficients, models, correlations, set_summary):
        if not frame.empty:
            frame.insert(0, "representation", args.representation)

    combined.to_csv(args.output_dir / "combined_item_shift_spread_transfer.csv", index=False)
    coefficients.to_csv(
        args.output_dir / "combined_shift_spread_performance_regression.csv", index=False
    )
    models.to_csv(args.output_dir / "combined_shift_spread_performance_models.csv", index=False)
    correlations.to_csv(
        args.output_dir / "combined_shift_spread_performance_correlations.csv", index=False
    )
    set_summary.to_csv(
        args.output_dir / "combined_shift_spread_performance_set_summary.csv", index=False
    )

    print(f"[shift-spread-combine] Loaded {len(combined)} run-item observations")
    print(
        f"[shift-spread-combine] Unique semantic items: {combined['item_key'].nunique()} "
        f"across {combined['run_id'].nunique()} runs"
    )
    primary = models[
        models["outcome"].eq("mean_true_class_probability")
        & models["model"].isin(
            [
                "shift_spread_interaction_set_fixed_effects",
                "relative_shift_set_fixed_effects",
            ]
        )
    ]
    if not primary.empty:
        print("[shift-spread-combine] Primary repeated-item models:")
        print(
            primary[
                [
                    "model",
                    "n_items",
                    "n_clusters",
                    "r_squared",
                    "delta_r_squared",
                    "geometry_permutation_p",
                    "covariance_type",
                ]
            ].to_string(index=False)
        )
    print(f"[shift-spread-combine] Results written to {args.output_dir}")


if __name__ == "__main__":
    main()
