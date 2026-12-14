#!/usr/bin/env python3
"""Does route legality differ under names? Re-analysis of stored responses.

    python archive_legality.py --responses path/to/scored_responses.csv \\
        --results path/to/trace_intervention/results --out legality_out

    # main ThinkAhead archive, using the project's own graph loader
    python archive_legality.py --responses main_runs.csv --use-project-graphs \\
        --out legality_main

Zero API calls. Reads generated text that already exists.

Why two extractions
-------------------
The pilot found a 3x per-step legality gap (Names .65%, Numeric .21%) while
Table 1A of the paper reports invalid candidate paths at .078 numeric versus
.074 names, i.e. no difference. Both cannot be right unless the two methods are
measuring different things, so this script runs both on identical text:

``candidate``  the project's own ``candidate_regex``: sequences of >=3 tokens
               with >=3 distinct graph nodes. A candidate is invalid if any
               consecutive pair is not an edge OR any node repeats. This is the
               Table 1A quantity and should reproduce its numbers.
``arrow``      maximal runs where consecutive node mentions are separated by
               nothing but an arrow, scored per step. This is what the logprob
               work measured.

If ``candidate`` reproduces Table 1A and ``arrow`` shows a gap, the difference
is in what counts as a route, not in the model's behaviour, and the pilot's 3x
is an artifact of the arrow rule. If both show a gap, Table 1A needs revisiting.

Inference is paired by graph with a cluster bootstrap over graphs, because
positions within a response are strongly dependent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ARROW = re.compile(r"\s*(?:->|-->|→|=>)\s*")


# ---------------------------------------------------------------------------
# Graph loading
# ---------------------------------------------------------------------------


def graphs_from_manifest(results: Path) -> dict[tuple[str, str], dict]:
    from labelgeom.extract import load_graph_views

    views = load_graph_views(results / "call_manifest.jsonl")
    return {
        key: {
            "labels": list(view.labels),
            "adjacency": {k: set(v) for k, v in view.adjacency.items()},
        }
        for key, view in views.items()
    }


def graphs_from_project(trial_ids: list[str]) -> dict[tuple[str, str], dict]:
    """Load graphs with the project's own loader (run inside the repo)."""

    from analysis.trace_intervention.config import ROOT
    from analysis.trace_intervention.sources import load_label_graph

    out = {}
    for trial_id in trial_ids:
        for naming in ("names_naming", "random_naming"):
            try:
                graph = load_label_graph(ROOT, trial_id, naming)
            except Exception as exc:
                print(f"  skipped {trial_id} {naming}: {exc}", file=sys.stderr)
                continue
            out[(trial_id, naming)] = {
                "labels": list(graph.labels),
                "adjacency": {k: set(v) for k, v in graph.adjacency.items()},
            }
    return out


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def label_pattern(labels) -> re.Pattern:
    ordered = sorted(set(labels), key=len, reverse=True)
    body = "|".join(re.escape(label) for label in ordered)
    return re.compile(rf"(?<![A-Za-z0-9_]){body}(?![A-Za-z0-9_])")


def arrow_chains(text: str, labels) -> list[list[str]]:
    """Maximal runs of node mentions separated only by an arrow."""

    hits = [(m.group(0), m.start(), m.end()) for m in label_pattern(labels).finditer(text)]
    chains, current = [], []
    for i, (label, start, end) in enumerate(hits):
        if i and ARROW.fullmatch(text[hits[i - 1][2] : start]):
            current.append(label)
        else:
            if len(current) > 1:
                chains.append(current)
            current = [label]
    if len(current) > 1:
        chains.append(current)
    return chains


def project_candidates(text: str, labels) -> list[list[str]] | None:
    """The project's own candidate extraction, when importable."""

    try:
        from analysis.mechanism_experiments.trace_dynamics import candidate_regex
    except ImportError:
        return None
    pattern = candidate_regex(list(labels))
    out = []
    for match in pattern.finditer(text):
        tokens = [t for t in re.split(r"\s*(?:->|-->|→|=>)\s*", match.group(0)) if t]
        tokens = [t for t in tokens if t in set(labels)]
        if len(tokens) >= 3 and len(set(tokens)) >= 3:
            out.append(tokens)
    return out


def score_path(path: list[str], adjacency: dict[str, set]) -> dict:
    """Per-step and whole-path legality, matching the paper's definition."""

    bad_edges = sum(
        1 for a, b in zip(path, path[1:]) if b not in adjacency.get(a, set())
    )
    revisit = len(set(path)) != len(path)
    return {
        "steps": len(path) - 1,
        "bad_steps": bad_edges,
        "invalid_path": int(bad_edges > 0 or revisit),
        "revisit": int(revisit),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def analyse(responses: pd.DataFrame, graphs: dict, text_col: str,
            trial_col: str, naming_col: str) -> pd.DataFrame:
    rows = []
    missing = 0
    for row in responses.itertuples():
        trial = str(getattr(row, trial_col))
        naming = str(getattr(row, naming_col))
        graph = graphs.get((trial, naming))
        if graph is None:
            missing += 1
            continue
        text = str(getattr(row, text_col) or "")
        labels, adjacency = graph["labels"], graph["adjacency"]

        record = {
            "trial_id": trial,
            "naming": naming,
            "condition": "Names" if naming == "names_naming" else "Numeric",
        }
        for method, paths in (("arrow", arrow_chains(text, labels)),
                              ("candidate", project_candidates(text, labels))):
            if paths is None:
                continue
            scores = [score_path(p, adjacency) for p in paths if len(p) > 1]
            record[f"{method}_n_paths"] = len(scores)
            record[f"{method}_steps"] = sum(s["steps"] for s in scores)
            record[f"{method}_bad_steps"] = sum(s["bad_steps"] for s in scores)
            record[f"{method}_invalid_paths"] = sum(s["invalid_path"] for s in scores)
            record[f"{method}_revisits"] = sum(s["revisit"] for s in scores)
        rows.append(record)
    if missing:
        print(f"  warning: {missing} responses had no matching graph", file=sys.stderr)
    return pd.DataFrame(rows)


def bootstrap_ratio(frame: pd.DataFrame, numerator: str, denominator: str,
                    iterations: int = 2000, seed: int = 0) -> dict:
    """Cluster-bootstrapped Names/Numeric rate ratio, resampling graphs."""

    rng = np.random.default_rng(seed)
    graphs = frame["trial_id"].unique()
    groups = {key: block for key, block in frame.groupby("trial_id")}

    def ratio(sample: pd.DataFrame) -> float:
        out = {}
        for condition in ("Names", "Numeric"):
            block = sample[sample["condition"] == condition]
            denom = block[denominator].sum()
            out[condition] = block[numerator].sum() / denom if denom else np.nan
        if not np.isfinite(out.get("Numeric", np.nan)) or out["Numeric"] == 0:
            return np.nan
        return out["Names"] / out["Numeric"]

    observed = ratio(frame)
    draws = np.empty(iterations)
    for i in range(iterations):
        picked = rng.choice(graphs, size=len(graphs), replace=True)
        draws[i] = ratio(pd.concat([groups[g] for g in picked], ignore_index=True))
    draws = draws[np.isfinite(draws)]
    if draws.size < 50:
        return {"ratio": observed, "ci_low": np.nan, "ci_high": np.nan, "draws": draws.size}
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"ratio": float(observed), "ci_low": float(low), "ci_high": float(high),
            "draws": int(draws.size)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=None,
                        help="trace_intervention results dir (graph source)")
    parser.add_argument("--use-project-graphs", action="store_true",
                        help="load graphs with the project's own loader instead")
    parser.add_argument("--out", type=Path, default=Path("legality_out"))
    parser.add_argument("--text-col", default="response_text")
    parser.add_argument("--trial-col", default="trial_id")
    parser.add_argument("--naming-col", default="naming")
    parser.add_argument("--filter", default="",
                        help="pandas query applied before analysis, e.g. "
                             "\"branch in ['none','control']\"")
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    responses = (pd.read_parquet(args.responses)
                 if args.responses.suffix == ".parquet"
                 else pd.read_csv(args.responses))
    if args.filter:
        responses = responses.query(args.filter)
    for column in (args.text_col, args.trial_col, args.naming_col):
        if column not in responses.columns:
            raise SystemExit(f"column {column!r} not in {list(responses.columns)}")
    print(f"{len(responses)} responses")

    if args.use_project_graphs:
        graphs = graphs_from_project(
            sorted(responses[args.trial_col].astype(str).unique()))
    elif args.results:
        graphs = graphs_from_manifest(args.results)
    else:
        raise SystemExit("pass --results or --use-project-graphs")
    print(f"{len(graphs)} graphs loaded")

    frame = analyse(responses, graphs, args.text_col, args.trial_col, args.naming_col)
    if frame.empty:
        raise SystemExit("no responses matched a graph")
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / "per_response.csv", index=False)

    methods = [m for m in ("candidate", "arrow") if f"{m}_steps" in frame.columns]
    if "candidate" not in methods:
        print("\n  note: the project's candidate_regex was not importable, so only\n"
              "  the arrow extraction ran. The Table 1A comparison needs both;\n"
              "  run this inside the repo to enable it.", file=sys.stderr)

    for method in methods:
        print("\n" + "=" * 74)
        print(f"EXTRACTION: {method}")
        print("=" * 74)
        summary = frame.groupby("condition").agg(
            responses=("trial_id", "size"),
            graphs=("trial_id", "nunique"),
            paths=(f"{method}_n_paths", "sum"),
            steps=(f"{method}_steps", "sum"),
            bad_steps=(f"{method}_bad_steps", "sum"),
            invalid_paths=(f"{method}_invalid_paths", "sum"),
        )
        summary["revisits"] = frame.groupby("condition")[f"{method}_revisits"].sum()
        summary["bad_edge_per_step"] = summary["bad_steps"] / summary["steps"]
        summary["revisit_per_path"] = summary["revisits"] / summary["paths"]
        summary["invalid_per_path"] = summary["invalid_paths"] / summary["paths"]
        print(summary.to_string(float_format=lambda x: f"{x:.4f}"))
        print("\n  bad edges and revisits are reported separately because they can\n"
              "  move in opposite directions, in which case a combined "
              "'invalid path'\n  measure cancels them and reads as null.")

        for label, num, den in (("bad-edge/step", f"{method}_bad_steps", f"{method}_steps"),
                                ("revisit/path", f"{method}_revisits", f"{method}_n_paths"),
                                ("invalid/path", f"{method}_invalid_paths",
                                 f"{method}_n_paths")):
            result = bootstrap_ratio(frame, num, den, args.iterations, args.seed)
            print(f"  {label:9} Names/Numeric ratio {result['ratio']:.2f}  "
                  f"95% CI [{result['ci_low']:.2f}, {result['ci_high']:.2f}]  "
                  f"(cluster bootstrap over {frame['trial_id'].nunique()} graphs)")

        if method == "candidate":
            print("\n  Table 1A reports invalid candidates: Numeric .078, Names .074")
            observed = summary["per_path_rate"].to_dict()
            print(f"  this run:                              "
                  f"Numeric {observed.get('Numeric', float('nan')):.3f}, "
                  f"Names {observed.get('Names', float('nan')):.3f}")

    if len(methods) == 2:
        print("\n" + "=" * 74)
        print("DIAGNOSIS")
        print("=" * 74)
        rates = {}
        for method in methods:
            block = frame.groupby("condition")[
                [f"{method}_bad_steps", f"{method}_steps"]].sum()
            rates[method] = (block[f"{method}_bad_steps"] / block[f"{method}_steps"])
        table = pd.DataFrame(rates)
        print(table.to_string(float_format=lambda x: f"{x:.5f}"))
        print("\n  If the two columns disagree, the extraction rule is doing the\n"
              "  work, not the model. Compare which text each method captures\n"
              "  before drawing any conclusion about names.")

    print(f"\nWrote outputs to {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
