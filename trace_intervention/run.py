"""Trace-level intervention experiment for representation-conditional CoT planning.

The archived analyses can show that recurrent, low-progress reasoning travels
with failure under arbitrary names, but not that the generated context is doing
any work. This experiment edits the model's own stored reasoning and lets it
continue, so the sequential context becomes a manipulated variable rather than
an observed one.

Unlike ``analysis/mechanism_experiments``, this runner calls a model API when
given ``--execute``. Planning, scoring, and statistics are entirely offline.

Run from the repository root.

    # 1. build and inspect the design; no API calls, no cost
    .venv/bin/python analysis/trace_intervention/run.py

    # 2. prove the whole pipeline offline on fabricated responses
    .venv/bin/python analysis/trace_intervention/run.py --simulate

    # 3. execute, resumable and checkpointed per call
    export OPENAI_API_KEY=...
    .venv/bin/python analysis/trace_intervention/run.py --execute

    # 4. score and summarise
    .venv/bin/python analysis/trace_intervention/run.py --analyze
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("DSPY_CACHEDIR", "/tmp/thinkahead-dspy-cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/thinkahead-matplotlib-cache")
os.environ.setdefault("DEBUG_MODEL_INTERACTION", "0")

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from analysis.mechanism_experiments.run import load_run_outcomes

from analysis.trace_intervention import execute as execute_module
from analysis.trace_intervention import scoring, stats
from analysis.trace_intervention.config import (
    BRANCHES,
    DEFAULT_PAIRS_PER_CELL,
    DEFAULT_REPLICATES,
    HIGHER_IS_WORSE,
    MAX_CALLS_DEFAULT,
    MAX_OUTPUT_TOKENS,
    MODEL,
    RESULTS,
    SEED,
    SIMULATION,
    TEMPERATURE,
)
from analysis.trace_intervention.interventions import build_manifest, matchable
from analysis.trace_intervention.sources import (
    build_all_sources,
    eligible_pairs,
    get_tokenizer,
    select_balanced_design,
)

MANIFEST_NAME = "call_manifest.jsonl"
RESPONSES_NAME = "api_responses.jsonl"


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def build_plan(args: argparse.Namespace) -> dict:
    encoding = get_tokenizer(args.tokenizer_file)
    outcomes = load_run_outcomes(ROOT)
    print(f"Archived GPT-4.1 CoT runs: {len(outcomes):,}")

    sources, screening = build_all_sources(ROOT, outcomes, encoding)
    print(f"Runs usable as a source prefix: {len(sources):,}")
    print(screening.to_string(index=False))

    sources = {
        key: source
        for key, source in sources.items()
        if matchable(source, encoding)
    }
    print(f"Runs whose branches can be length-matched: {len(sources):,}")

    pairs = eligible_pairs(sources)
    print(f"Matched Numeric/Names pairs available: {len(pairs):,}")

    selected, balance = select_balanced_design(
        pairs, sources, args.pairs_per_cell, args.seed, args.balance_draws
    )
    print(f"Selected pairs: {len(selected)} across {selected.selection_cell.nunique()} cells")
    print(
        f"Restricted randomization over {balance['draws']} draws "
        f"(seed {balance['chosen_seed']}): baseline gap "
        f"{balance['selected_baseline_gap']:+.3f} against pool "
        f"{balance['pool_baseline_gap']:+.3f}"
    )

    context = sample_context(outcomes, sources, selected)
    print("\nHow much of the representation effect reaches the design:")
    print(context.to_string(index=False))

    build = build_manifest(selected, sources, encoding, args.model, args.replicates)
    return {
        "encoding": encoding,
        "sources": sources,
        "screening": screening,
        "sample_context": context,
        "eligible": pairs,
        "selected": selected,
        "manifest": build.manifest,
        "source_features": build.source_features,
    }


def sample_context(
    outcomes: pd.DataFrame, sources: dict, selected: pd.DataFrame
) -> pd.DataFrame:
    """How much of the representation effect survives into the source pool.

    Two screens shrink it before any intervention happens. The 100 Names
    length-limit failures have no retained text, so they can never be trace
    sources; and requiring a trace longer than the prefix budget preferentially
    removes short successful Numeric runs. Reporting all three levels keeps the
    restriction visible in the output rather than only in the discussion.
    """

    stored = outcomes[outcomes.reasoning.notna()]
    pool_keys = {
        (str(source.trial_id), int(source.task_id), str(source.naming))
        for source in sources.values()
    }
    in_pool = np.array(
        [
            (str(row.trial_id), int(row.task_id), str(row.naming)) in pool_keys
            for row in outcomes.itertuples()
        ]
    )
    pool = outcomes.loc[in_pool]
    chosen = set(selected.pair_id)
    is_picked = np.array(
        [f"{row.trial_id}|{row.task_id}" in chosen for row in pool.itertuples()]
    )
    picked = pool.loc[is_picked]

    rows = []
    for label, frame in (
        ("all_runs", outcomes),
        ("runs_with_stored_trace", stored),
        ("eligible_source_pool", pool),
        ("selected_sources", picked),
    ):
        means = frame.groupby("naming").reward.mean()
        rows.append(
            {
                "population": label,
                "n_runs": len(frame),
                "numeric_reward": means.get("random_naming", float("nan")),
                "names_reward": means.get("names_naming", float("nan")),
                "names_minus_numeric": means.get("names_naming", float("nan"))
                - means.get("random_naming", float("nan")),
            }
        )
    return pd.DataFrame(rows)


def write_plan(plan: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = plan["manifest"]
    plan["screening"].to_csv(output_dir / "source_screening.csv", index=False)
    plan["sample_context"].to_csv(output_dir / "sample_context.csv", index=False)
    plan["eligible"].to_csv(output_dir / "eligible_pairs.csv", index=False)
    plan["selected"].to_csv(output_dir / "selected_pairs.csv", index=False)
    plan["source_features"].to_csv(output_dir / "source_features.csv", index=False)
    manifest.drop(columns=["messages_json"]).to_csv(
        output_dir / "call_manifest.csv", index=False
    )
    with (output_dir / MANIFEST_NAME).open("w", encoding="utf-8") as handle:
        for record in manifest.to_dict("records"):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def guard_manifest(manifest: pd.DataFrame, output_dir: Path) -> None:
    """Refuse to mix a rebuilt design with responses collected under another one.

    Only applies once responses exist. Before any call has been made the design
    is free to change.
    """

    stored_path = output_dir / MANIFEST_NAME
    responses_path = output_dir / RESPONSES_NAME
    if not stored_path.exists() or not responses_path.exists():
        return
    stored = {json.loads(line)["call_id"] for line in stored_path.open(encoding="utf-8")}
    if stored != set(manifest.call_id):
        raise SystemExit(
            f"{responses_path} holds responses for a different design than the one "
            "just rebuilt.\nSelection parameters (--pairs-per-cell, --replicates, "
            "--seed, --model) must not change once calls have been made.\n"
            "Use a fresh --output-dir for a different design."
        )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def fmt(value: float, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value:.{digits}f}"


def fmt_p(value: float) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return "<.001" if value < 0.001 else f"{value:.3f}".lstrip("0")


def summary_table(summary: pd.DataFrame, outcome: str, summary_type: str) -> str:
    block = summary[
        (summary.outcome == outcome) & (summary.summary_type == summary_type)
    ]
    if block.empty:
        return "_No estimates available._\n"
    has_condition = "condition" in block.columns and block.condition.notna().any()
    header = ["Branch"] + (["Condition"] if has_condition else [])
    header += ["n", "Mean", "95% CI", "Holm p", "MDE(80%)", "Reading"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in block.itertuples():
        cells = [row.branch] + ([row.condition] if has_condition else [])
        cells += [
            str(int(row.n)),
            fmt(row.mean),
            f"[{fmt(row.ci95_low)}, {fmt(row.ci95_high)}]",
            fmt_p(row.p_holm),
            fmt(row.mde80),
            row.interpretation,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_report(
    results: dict, output_dir: Path, simulated: bool, context: pd.DataFrame | None
) -> Path:
    summary = results["summary"]
    lines: list[str] = ["# Trace-intervention experiment", ""]
    if simulated:
        lines += [
            "> **SIMULATED DATA.** These responses were fabricated offline to "
            "exercise the pipeline. Every number below is meaningless as "
            "evidence and must never reach the paper.",
            "",
        ]

    lines += [
        "Each branch edits one archived GPT-4.1 CoT trace at a fixed 768-token "
        "prefix, appends a synthetic segment inside the assistant turn, and asks "
        "for the same neutral continuation. All contrasts are within the same "
        "stored prefix; the interaction is within the same graph and prompt.",
        "",
        "768 tokens is the earliest prefix budget at which the project's own "
        "trajectory analysis finds a Names-versus-Numeric difference in immediate "
        "candidate repetition (+.030, CI [.013, .049], Holm p=.003). The same "
        "measure is null at 256 and 512, so editing earlier would intervene where "
        "no process difference has been established.",
        "",
        "**Only the `within_representation` contrasts are confirmatory.** The "
        "cross-representation summaries are descriptive: the reward gap among "
        "analysable traces is about 4 points, and no design that fits this "
        "archive can detect an interaction that small. Every row carries the "
        "smallest effect it could have detected (`MDE(80%)`), so a null is never "
        "quoted without its power.",
        "",
        "Branches: `none` inserts nothing, `control` inserts graph-neutral filler, "
        "`recurrence_injection` restates the trace's own most recent candidate "
        "verbatim, `state_anchor` restates the same content as a state summary, "
        "`partial_rescue` names one true available move, `false_connection` names "
        "one fabricated move in a character-identical sentence.",
        "",
        "## What the sample can still show",
        "",
        "Two screens shrink the representation effect before any edit happens: "
        "the 100 Names length-limit failures have no retained text, and requiring "
        "a trace longer than the prefix budget preferentially removes short "
        "successful Numeric runs. This is the scope of the experiment, and it is "
        "why the cross-representation rows are descriptive.",
        "",
    ]
    if context is not None:
        lines += ["| Population | Runs | Numeric | Names | Names - Numeric |", "|---|---|---|---|---|"]
        for row in context.itertuples():
            lines.append(
                f"| {row.population} | {row.n_runs} | {fmt(row.numeric_reward)} | "
                f"{fmt(row.names_reward)} | {fmt(row.names_minus_numeric)} |"
            )
    lines += [
        "",
        "## Design checks",
        "",
    ]
    check = results["design_check"]
    lines += ["| Check | Value | Reference | Note |", "|---|---|---|---|"]
    for row in check.itertuples():
        lines.append(
            f"| {row.check} | {fmt(row.value, 2)} | {fmt(row.reference, 2)} | {row.detail} |"
        )

    lines += [
        "",
        "## Paradigm check: does continuation reproduce the representation gap?",
        "",
        "Names minus Numeric on reward, paired by graph and prompt, at each branch. "
        "Descriptive only: the gap left in this sample is a few points and the "
        "contrast cannot resolve that, so read the direction and the interval, not "
        "the p-value. A reversal here would be a warning; a null is expected.",
        "",
        summary_table(summary, "reward", "representation_gap"),
        "## Manipulation checks",
        "",
        "Rates at which the injected edges appear in the continuation. These are "
        "differences from `control`, so the control's own baseline rate is already "
        "removed. A null here would mean the model does not treat inserted text as "
        "its own reasoning, which would invalidate every other branch.",
        "",
        summary_table(summary, "false_edge_uptake", "within_representation"),
        summary_table(summary, "hint_edge_uptake", "within_representation"),
        "## Primary outcome: reward",
        "",
        "Within-representation, branch minus control.",
        "",
        summary_table(summary, "reward", "within_representation"),
        "Representation-conditional test: (branch minus control) under Names minus "
        "the same difference under Numeric.",
        "",
        summary_table(summary, "reward", "interaction"),
        "## Process outcome: recurrence in the continuation",
        "",
        "Whether an injected repetition begets further repetition. The archived "
        "analyses can only report this as an odds ratio between a repeat and the "
        "next repeat; here the first repeat is imposed.",
        "",
        summary_table(
            summary, "continuation_adjacent_repeat_fraction", "within_representation"
        ),
        "## Secondary outcomes",
        "",
    ]
    for outcome in ("success", "unusable", "truncated"):
        direction = " (higher is worse)" if outcome in HIGHER_IS_WORSE else ""
        lines += [f"### {outcome}{direction}", "", summary_table(summary, outcome, "within_representation")]

    lines += [
        "## Reading these numbers",
        "",
        "* `within_representation` is the confirmatory part: what the inserted "
        "segment did, holding the graph, the prompt, and the preceding trace "
        "fixed. Holm correction runs across the five branch contrasts within each "
        "(summary, outcome) family. Describe these as a priori contrasts of "
        "primary interest, never as pre-registered.",
        "* `interaction` and `representation_gap` are descriptive. Report the "
        "direction and interval, and say the design cannot resolve an effect of "
        "the size that remains in this sample.",
        "* `inconclusive (underpowered)` in the Reading column means the observed "
        "effect is smaller than what the contrast could have detected. That is an "
        "absence of evidence, not evidence of absence.",
        "* What a positive false-edge result establishes is that the generated "
        "context is load-bearing: the model acts on claims it believes it wrote. "
        "It does **not** establish that recurrence mediates the representation "
        "effect. Injecting a repeat is not the same event as a trace falling into "
        "one, so the causal claim available here is sufficiency of repetitive "
        "context, not mediation.",
        "",
    ]
    path = output_dir / "trace_intervention_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    parser.add_argument("--pairs-per-cell", type=int, default=DEFAULT_PAIRS_PER_CELL)
    parser.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--balance-draws",
        type=int,
        default=100,
        help="Restricted-randomization draws; 1 disables balancing",
    )
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--max-output-tokens", type=int, default=MAX_OUTPUT_TOKENS)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--tokenizer-file", type=Path, default=None)
    parser.add_argument(
        "--assumed-output-tokens",
        type=int,
        default=None,
        help="Override the cost estimate; default is derived from the archive",
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=MAX_CALLS_DEFAULT,
        help="Refuse to execute a design larger than this",
    )
    parser.add_argument(
        "--execute", action="store_true", help="Make the API calls (spends money)"
    )
    parser.add_argument(
        "--analyze", action="store_true", help="Score stored responses and summarise"
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Fabricate responses offline and run the full analysis on them",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = SIMULATION if args.simulate else args.output_dir
    # Fail before the ~40s design build rather than after it.
    if args.execute and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY is not set, so --execute cannot run.\n"
            '  export OPENAI_API_KEY="sk-..."\n'
            "Drop --execute to build and inspect the design for free."
        )
    plan = build_plan(args)
    manifest = plan["manifest"]

    if not args.simulate:
        guard_manifest(manifest, output_dir)
    write_plan(plan, output_dir)

    # Estimate the continuation length from the archived traces themselves: what
    # each run still had left to write after the prefix cut, plus the answer
    # block. Far closer than a flat guess, and it moves with the prefix budget.
    features = plan["source_features"]
    assumed = args.assumed_output_tokens
    if assumed is None:
        leftover = (features.trace_tokens - features.prefix_tokens).mean()
        assumed = int(leftover) + 120
    estimate = execute_module.estimate_cost(manifest, assumed)
    print(
        f"\nPlanned calls: {estimate['calls']}"
        f"\n  prompt tokens: {estimate['prompt_tokens']:,.0f}"
        f"\n  expected output tokens: {estimate['assumed_output_tokens']:,.0f}"
        f" ({assumed:,}/call, from what the archived traces had left to write)"
        f"\n  rough cost at list prices: ${estimate['estimated_usd']:,.2f}"
        f"\nDesign written to: {output_dir}"
    )
    print(
        "Branches per source: " + ", ".join(BRANCHES) + f" (x{args.replicates} replicates)"
    )

    responses_path = output_dir / RESPONSES_NAME
    if args.simulate:
        execute_module.simulate_manifest(manifest, plan["sources"], responses_path)
        print(f"\nSimulated responses written to {responses_path}")
    elif args.execute:
        if len(manifest) > args.max_calls:
            raise SystemExit(
                f"This design is {len(manifest)} calls, above the --max-calls "
                f"guard of {args.max_calls} (about "
                f"${estimate['estimated_usd']:,.2f}). Reduce --pairs-per-cell or "
                "--replicates, or raise --max-calls deliberately."
            )
        execute_module.execute_manifest(
            manifest,
            responses_path,
            max_workers=args.max_workers,
            temperature=args.temperature,
            max_tokens=args.max_output_tokens,
            retries=args.retries,
        )

    if args.analyze or args.simulate:
        responses = execute_module.load_responses(responses_path)
        if responses.empty:
            raise SystemExit(f"No responses found in {responses_path}")
        scored = scoring.score_responses(
            manifest, responses, plan["sources"], plan["encoding"]
        )
        scored.drop(columns=["continuation_reasoning"], errors="ignore").to_csv(
            output_dir / "scored_responses.csv", index=False
        )
        scoring.completeness_report(scored).to_csv(
            output_dir / "branch_coverage.csv", index=False
        )
        results = stats.run_all(scored, manifest)
        for name, frame in results.items():
            frame.to_csv(output_dir / f"{name}.csv", index=False)
        report = write_report(
            results, output_dir, args.simulate, plan.get("sample_context")
        )
        print(f"\nReport written to {report}")
        primary = results["summary"]
        print(
            primary[
                (primary.outcome == "reward")
                & (primary.summary_type == "within_representation")
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
