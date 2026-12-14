#!/usr/bin/env python3
"""Measure GPT-4.1's own predictive state at the points where it names a node.

Two stages, run separately so the expensive one happens once:

    # 1. collect (needs OPENAI_API_KEY; ~432 calls, resumable)
    python run_logprobs.py collect \\
        --results path/to/trace_intervention/results --out out/logprobs.jsonl

    # 2. analyse (offline, re-runnable)
    python run_logprobs.py analyse \\
        --results trace_intervention/results \\
        --logprobs out/logprobs.jsonl --outdir out

Add ``--simulate`` to stage 1 to fabricate API-shaped data and exercise the
whole pipeline with no network and no key.

The primary comparison is paired Names versus Numeric on ``adjacency_mass``:
of the probability the model places on emitting some node, what share sits on a
node actually reachable from where it is. Unlike every embedding measure in
this project, that is read off the planning model itself.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from labelgeom.extract import load_graph_views
from labelgeom.stats import holm
from logprobs.collect import run as run_collection, simulate_call
from logprobs.measures import measure_completion, summarise
from logprobs import tokenization as tok
from logprobs.tokenization import (
    LabelResolver,
    collision_report,
    tiktoken_first_tokens,
)

PRIMARY = ("mean_adjacency_mass", "top1_adjacent_rate", "mean_route_node_entropy")
SECONDARY = (
    "mean_node_mass",
    "mean_node_entropy",
    "emitted_adjacent_rate",
    "mean_emitted_rank",
    "mean_ambiguous_mass",
    "mean_route_ambiguous_mass",
)
DIAGNOSTIC = (
    "mean_surprisal",
    "mean_coverage",
    "mean_entropy_all",
    "any_candidate_ambiguous_rate",
)


def check_resolution(calls: pd.DataFrame, floor: float = 0.20) -> list[str]:
    """Refuse to report when label resolution has collapsed in some condition.

    ``node_mass`` is measured at positions where a label demonstrably WAS
    emitted, so it should be high. A condition whose median sits near zero means
    no candidate token matched any label there -- a resolver failure, not a
    finding. Without this guard the pipeline happily prints one arm against an
    all-zero arm at p < .0001, which looks like an enormous effect and is
    nothing at all.
    """

    problems = []
    for condition, block in calls.groupby("condition"):
        median = float(block["mean_node_mass"].median())
        if not (median > floor):
            problems.append(
                f"{condition}: median node_mass = {median:.4f} (floor {floor}). "
                "No candidate token resolved to a graph label, so every "
                "label-restricted measure is empty for this condition."
            )
    return problems


def load_manifest(results: Path) -> pd.DataFrame:
    manifest = results / "call_manifest.jsonl"
    if not manifest.exists():
        raise SystemExit(
            f"No manifest at {manifest}\n"
            f"  --results must point at the trace_intervention 'results' directory,\n"
            f"  the one containing call_manifest.jsonl and cell_means.csv.\n"
            f"  e.g. --results trace_intervention/results"
        )
    rows = []
    with (results / "call_manifest.jsonl").open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def cmd_collect(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.results)
    if args.branches:
        manifest = manifest[manifest.branch.isin(args.branches.split(","))]
    if args.limit:
        manifest = manifest.head(args.limit)
    print(f"{len(manifest)} calls selected")

    if args.simulate:
        views = load_graph_views(args.results / "call_manifest.jsonl")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w") as handle:
            for i, row in enumerate(manifest.to_dict("records")):
                view = views[(row["trial_id"], row["naming"])]
                record = simulate_call(
                    row,
                    labels=list(view.labels),
                    adjacency={k: list(v) for k, v in view.adjacency.items()},
                    seed=i,
                    adjacency_bias=0.85 if row["naming"] == "random_naming" else 0.65,
                )
                handle.write(json.dumps(record) + "\n")
        print(f"simulated {len(manifest)} records -> {args.out}")
        print("SIMULATED DATA. Not a result.")
        return 0

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY is not set", file=sys.stderr)
        return 2
    run_collection(
        manifest.to_dict("records"),
        out_path=args.out,
        base_url=args.base_url,
        api_key=api_key,
        max_workers=args.max_workers,
        max_tokens=args.max_tokens,
    )
    return 0


def cmd_analyse(args: argparse.Namespace) -> int:
    views = load_graph_views(args.results / "call_manifest.jsonl")
    manifest = load_manifest(args.results).set_index("call_id")

    # One resolver per label set, built from the model's real tokenization.
    resolvers: dict[str, LabelResolver] = {}
    modes: set[str] = set()
    for (trial_id, naming), view in views.items():
        key = f"{trial_id}|{naming}"
        first = None if args.resolver == "prefix" else tiktoken_first_tokens(list(view.labels))
        if first is None and args.resolver == "tokenizer":
            raise SystemExit(f"--resolver tokenizer unavailable: {tok.LAST_TOKENIZER_ERROR}")
        resolvers[key] = LabelResolver.build(list(view.labels), first_tokens=first)
        modes.add(resolvers[key].mode)

    if "prefix" in modes:
        print(
            "\n" + "!" * 72 + "\n"
            "WARNING: falling back to STRING-PREFIX resolution.\n"
            "  Under o200k_base a digit run of up to three characters is ONE token,\n"
            "  so ' 1' is a committed emission of node 1, not a prefix of 10-19.\n"
            "  The prefix rule splits that mass across eleven phantom candidates,\n"
            "  which deflates adjacency_mass and inflates node_entropy in the\n"
            "  Numeric condition ONLY. That is large enough to invert the primary\n"
            "  comparison. Fix the tokenizer and re-run before reading any result.\n"
            f"  reason: {tok.LAST_TOKENIZER_ERROR or 'forced with --resolver prefix'}\n"
            + "!" * 72 + "\n",
            file=sys.stderr,
        )

    print(f"[1/3] measuring positions (resolver: {'/'.join(sorted(modes))})")
    rows, positions = [], []
    simulated = False
    with args.logprobs.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("status") != "ok":
                continue
            simulated = simulated or bool(record.get("simulated"))
            call_id = record["call_id"]
            if call_id not in manifest.index:
                continue
            meta = manifest.loc[call_id]
            view = views[(meta["trial_id"], meta["naming"])]
            measured = measure_completion(
                record["logprobs"],
                labels=list(view.labels),
                adjacency={k: list(v) for k, v in view.adjacency.items()},
                resolver=resolvers[f"{meta['trial_id']}|{meta['naming']}"],
            )
            summary = summarise(measured, min_coverage=args.min_coverage)
            summary.update(
                resolver_mode=resolvers[f"{meta['trial_id']}|{meta['naming']}"].mode,
                call_id=call_id,
                trial_id=meta["trial_id"],
                naming=meta["naming"],
                condition="Names" if meta["naming"] == "names_naming" else "Numeric",
                branch=meta["branch"],
            )
            rows.append(summary)
            for position in measured:
                item = position.as_dict()
                item.update(call_id=call_id, condition=summary["condition"],
                            branch=meta["branch"], trial_id=meta["trial_id"])
                positions.append(item)

    if not rows:
        print("no usable records", file=sys.stderr)
        return 1

    calls = pd.DataFrame(rows)
    args.outdir.mkdir(parents=True, exist_ok=True)
    calls.to_csv(args.outdir / "per_call.csv", index=False)
    pd.DataFrame(positions).to_csv(args.outdir / "per_position.csv", index=False)
    print(f"      {len(calls)} calls, {len(positions)} label positions")

    failures = check_resolution(calls)
    if failures:
        print("\n" + "!" * 72, file=sys.stderr)
        print("LABEL RESOLUTION FAILED - refusing to report comparisons.", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        print(
            "  Check that first tokens match what the model emits. Per-position\n"
            "  output was still written so the token strings can be inspected:\n"
            f"  {args.outdir / 'per_position.csv'}  (column 'token')\n"
            "  Compare against --resolver prefix to see which side is at fault.",
            file=sys.stderr,
        )
        print("!" * 72 + "\n", file=sys.stderr)
        return 3

    print("[2/3] tokenizer collision diagnostics")
    diag = []
    for naming in ("names_naming", "random_naming"):
        labels = sorted(
            {l for (t, n), v in views.items() if n == naming for l in v.labels}
        )
        report = collision_report(labels)
        report["condition"] = "Names" if naming == "names_naming" else "Numeric"
        first = tiktoken_first_tokens(labels)
        if first is not None:
            report["true_first_token_distinct"] = float(len(set(first.values())))
        diag.append(report)
    diag = pd.DataFrame(diag)
    diag.to_csv(args.outdir / "tokenizer_diagnostics.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(diag[["condition", "n_labels", "proper_prefix_fraction",
                    "max_labels_sharing_a_prefix", "prefix2_ambiguous_fraction",
                    "prefix3_ambiguous_fraction"]]
              .to_string(index=False))

    print("[3/3] paired Names vs Numeric")
    branches = args.branches.split(",") if args.branches else None
    subset = calls[calls.branch.isin(branches)] if branches else calls
    per_graph = (
        subset.groupby(["trial_id", "condition"])[
            list(PRIMARY + SECONDARY + DIAGNOSTIC)
        ]
        .mean()
        .reset_index()
    )
    per_graph.to_csv(args.outdir / "per_graph.csv", index=False)

    results = []
    for measure in PRIMARY + SECONDARY + DIAGNOSTIC:
        wide = per_graph.pivot(index="trial_id", columns="condition", values=measure)
        if not {"Names", "Numeric"} <= set(wide.columns):
            continue
        diff = (wide["Names"] - wide["Numeric"]).dropna()
        if len(diff) < 5:
            continue
        p = _paired_permutation(diff.to_numpy(), seed=args.seed)
        results.append(
            {
                "measure": measure,
                "family": "primary" if measure in PRIMARY
                else ("secondary" if measure in SECONDARY else "diagnostic"),
                "n_pairs": len(diff),
                "names_mean": float(wide["Names"].mean()),
                "numeric_mean": float(wide["Numeric"].mean()),
                "mean_diff": float(diff.mean()),
                "ci_low": float(np.percentile(_boot(diff.to_numpy(), args.seed), 2.5)),
                "ci_high": float(np.percentile(_boot(diff.to_numpy(), args.seed), 97.5)),
                "p_permutation": p,
            }
        )
    table = pd.DataFrame(results)
    for family, block in table.groupby("family"):
        if family != "diagnostic":
            table.loc[block.index, "p_holm"] = holm(block["p_permutation"].to_numpy())
    table.to_csv(args.outdir / "paired_tests.csv", index=False)

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    if simulated:
        print("\n" + "=" * 72)
        print("SIMULATED DATA - these numbers are fabricated, not a result.")
        print("=" * 72)
    print(f"\nWrote outputs to {args.outdir}/")
    return 0


def _paired_permutation(diff: np.ndarray, iterations: int = 20_000, seed: int = 0) -> float:
    """Exact-style sign-flip test: under the null, each pair's sign is arbitrary."""

    rng = np.random.default_rng(seed)
    observed = abs(diff.mean())
    signs = rng.choice([-1.0, 1.0], size=(iterations, len(diff)))
    null = np.abs((signs * diff).mean(axis=1))
    return float((int((null >= observed).sum()) + 1) / (iterations + 1))


def _boot(diff: np.ndarray, seed: int = 0, iterations: int = 10_000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(iterations, len(diff)))
    return diff[idx].mean(axis=1)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    collect = sub.add_parser("collect", help="re-issue calls with logprobs on")
    collect.add_argument("--results", type=Path, required=True)
    collect.add_argument("--out", type=Path, required=True)
    collect.add_argument("--base-url", default="https://api.openai.com/v1")
    collect.add_argument("--max-workers", type=int, default=4)
    collect.add_argument("--max-tokens", type=int, default=20_000)
    collect.add_argument("--branches", default="none,control",
                         help="comma-separated; empty for all six")
    collect.add_argument("--limit", type=int, default=0)
    collect.add_argument("--simulate", action="store_true",
                         help="fabricate API-shaped data, no network")
    collect.set_defaults(func=cmd_collect)

    analyse = sub.add_parser("analyse", help="measure and test collected logprobs")
    analyse.add_argument("--results", type=Path, required=True)
    analyse.add_argument("--logprobs", type=Path, required=True)
    analyse.add_argument("--outdir", type=Path, default=Path("logprob_out"))
    analyse.add_argument("--branches", default="none,control")
    analyse.add_argument("--min-coverage", type=float, default=0.90)
    analyse.add_argument(
        "--resolver",
        choices=("auto", "tokenizer", "prefix"),
        default="auto",
        help="auto: use tiktoken if installed, else warn and fall back. "
        "prefix: force the (incorrect) string-prefix rule, for comparison only.",
    )
    analyse.add_argument("--seed", type=int, default=20_260_726)
    analyse.set_defaults(func=cmd_analyse)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
