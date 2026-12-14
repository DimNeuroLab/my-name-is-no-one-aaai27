#!/usr/bin/env python3
"""Compare temporary rebuilt tables with the frozen tables.

CSV structure and nonnumeric fields must match exactly. Numeric values are
compared with tight tolerances. Leave-one-participant-out Spearman values use a
5e-3 absolute tolerance because tied-rank implementations can differ in the
third decimal across compatible SciPy versions; deviations of this size do not
change any leave-one-participant-out quantity at the three-decimal precision
reported in the supplement.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FILES = (
    "factorial_12_cells.csv",
    "neutral_contrast_standard_models.csv",
    "neutral_contrast_reasoning_models.csv",
    "high_powered_call_accounting.csv",
    "human_reference_participants.csv",
    "human_loo_graph_correlations.csv",
    "benchmark_summary_extended.csv",
    "benchmark_by_depth_grid.csv",
    "factorial_paired_contrasts.csv",
)


def compare_csv(generated: Path, reference: Path, atol: float) -> list[str]:
    left = pd.read_csv(generated)
    right = pd.read_csv(reference)
    problems: list[str] = []
    if list(left.columns) != list(right.columns):
        return [f"columns differ: {list(left.columns)} != {list(right.columns)}"]
    if len(left) != len(right):
        return [f"row count differs: {len(left)} != {len(right)}"]
    for column in left.columns:
        lnum = pd.to_numeric(left[column], errors="coerce")
        rnum = pd.to_numeric(right[column], errors="coerce")
        numeric_mask = lnum.notna() & rnum.notna()
        mixed_mask = lnum.notna() ^ rnum.notna()
        if mixed_mask.any():
            problems.append(f"{column}: numeric/non-numeric mismatch")
            continue
        if numeric_mask.any():
            if not np.allclose(
                lnum[numeric_mask].to_numpy(float),
                rnum[numeric_mask].to_numpy(float),
                rtol=1e-9,
                atol=atol,
                equal_nan=True,
            ):
                delta = np.max(np.abs(
                    lnum[numeric_mask].to_numpy(float)
                    - rnum[numeric_mask].to_numpy(float)
                ))
                problems.append(f"{column}: maximum numeric difference {delta:.6g}")
        text_mask = ~numeric_mask
        if text_mask.any():
            ltxt = left.loc[text_mask, column].fillna("").astype(str).to_numpy()
            rtxt = right.loc[text_mask, column].fillna("").astype(str).to_numpy()
            if not np.array_equal(ltxt, rtxt):
                problems.append(f"{column}: text values differ")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated-dir", required=True, type=Path)
    parser.add_argument("--reference-dir", required=True, type=Path)
    args = parser.parse_args()

    all_problems: list[str] = []
    for name in FILES:
        generated = args.generated_dir / name
        reference = args.reference_dir / name
        if not generated.is_file() or not reference.is_file():
            all_problems.append(f"{name}: missing generated or reference file")
            continue
        atol = 5e-3 if name == "human_loo_graph_correlations.csv" else 1e-8
        problems = compare_csv(generated, reference, atol)
        all_problems.extend(f"{name}: {problem}" for problem in problems)

    if all_problems:
        print("FAIL: rebuilt table comparison", file=sys.stderr)
        for problem in all_problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print(f"PASS: {len(FILES)} rebuilt tables match frozen values")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
