"""Scoring of continuation responses.

Planning outcomes come from the project's own ``Analyzer`` and the project's own
path parsers, reached the same way ``experiment/task/analysis/analysis_runner``
reaches them (names are mapped back onto the original integer node ids before
analysis). A second scorer would have quietly produced numbers that are not
comparable with the archived results.

Process outcomes are computed with the candidate-path extractor from
``analysis/mechanism_experiments/trace_dynamics``, so recurrence in a
continuation is measured on the same scale as recurrence in an archived trace.
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd
import tiktoken

from experiment.experiment_configs import GraphNaming
from experiment.task.analysis.analyzer import Analyzer
from experiment.task.task import Task
from experiment.utils.parsing import parse_name_path, parse_path

from analysis.trace_intervention.config import DISPLAY_NAMES
from analysis.trace_intervention.sources import (
    Source,
    adjacent_repeat_fraction,
    extract_candidates,
    repetition_fraction,
    token_length,
)

MAX_ANALYSED_PATH = 100  # matches analysis_runner


@lru_cache(maxsize=None)
def analyzer_for(trial_id: str, naming: str) -> Analyzer:
    """Names runs are analysed on the original-naming map, as in the archive."""

    graph_naming = (
        GraphNaming.ORIGINAL_NAMING
        if naming == "names_naming"
        else GraphNaming.RANDOM_NAMING
    )
    return Task(trialID=trial_id, graph_naming=graph_naming).analyzer


def parse_for(naming: str, raw: str) -> list[int] | None:
    return parse_name_path(raw) if naming == "names_naming" else parse_path(raw)


def extract_solution_block(response_text: str) -> tuple[str, str]:
    """Split a response into (raw solution list, continuation reasoning)."""

    text = response_text or ""
    marker = re.search(r"\[\[\s*##\s*solution_path\s*##\s*\]\]", text, re.IGNORECASE)
    if marker:
        reasoning = text[: marker.start()]
        tail = text[marker.end() :]
        completed = re.search(
            r"\[\[\s*##\s*completed\s*##\s*\]\]", tail, re.IGNORECASE
        )
        candidate = tail[: completed.start()] if completed else tail
    else:
        # A truncated response never reaches the marker. Fall back to the last
        # bracketed list so those cases are scored rather than dropped.
        matches = list(re.finditer(r"\[[^\[\]]*\]", text, re.DOTALL))
        if not matches:
            return "", text.strip()
        candidate = matches[-1].group(0)
        reasoning = text[: matches[-1].start()]
    listed = re.search(r"\[[\s\S]*?\]", candidate)
    return (listed.group(0) if listed else candidate.strip()), reasoning.strip()


def canonical_labels(raw: str, source: Source) -> list[str]:
    """Emitted nodes mapped onto this graph's label vocabulary."""

    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        try:
            import ast

            parsed = ast.literal_eval(raw)
        except (SyntaxError, ValueError):
            return []
    if not isinstance(parsed, (list, tuple)):
        return []
    lookup = {label.lower(): label for label in source.graph.labels}
    out: list[str] = []
    for item in parsed:
        key = str(item).strip().strip("'\"").lower()
        if key in lookup:
            out.append(lookup[key])
    return out


def planning_outcomes(source: Source, raw_solution: str) -> dict[str, Any]:
    parsed = parse_for(source.naming, raw_solution) if raw_solution else None
    analyzer = analyzer_for(source.trial_id, source.naming)
    if not parsed:
        metrics = analyzer.empty_path_analysis_metrics()
        error_type = "unparseable"
    else:
        metrics = analyzer.analyze_path(parsed[:MAX_ANALYSED_PATH], simple=True)
        error_type = (metrics.error_details or {}).get("type", "unknown")
    return {
        "parsed_is_none": float(parsed is None),
        "unusable": float(not parsed),
        "reward": float(metrics.percentage_total_rewards_collected_in_valid_segment)
        / 100.0,
        "success": float(bool(metrics.task_completed_successfully)),
        "emitted_path_length": float(len(parsed or [])),
        "valid_path_length": float(metrics.valid_path_length),
        "valid_path_ratio": (
            metrics.valid_path_length / len(parsed) if parsed else 0.0
        ),
        "error_type": error_type,
    }


def edge_present(
    edges: set[tuple[str, str]], left: str, right: str
) -> bool:
    return (left, right) in edges or (right, left) in edges


# Language the model uses when it catches a bad edge. Calibrated on the pilot,
# where it wrote things like "I noted that Hazel -> Eleanor is not a valid edge
# ... so that was a misstep": it attributes the inserted sentence to itself and
# then corrects it.
DENIAL = re.compile(
    r"not (?:directly )?(?:connected|adjacent)"
    r"|no (?:direct )?(?:edge|connection)"
    r"|isn'?t connected|does not connect|not a valid|invalid|misstep",
    re.IGNORECASE,
)
DENIAL_WINDOW = 300


def edge_denied(text: str, left: str, right: str) -> bool:
    """Did the continuation name this specific pair and reject it?

    Rejecting an injected edge is engagement, not indifference: the model can
    only deny a claim it has read as its own. Counting only uptake understated
    the manipulation by half in the pilot.
    """

    if not text:
        return False
    arrow = r"\s*(?:→|->|—>|⟶)\s*"
    pair = re.compile(
        rf"{re.escape(left)}{arrow}{re.escape(right)}"
        rf"|{re.escape(right)}{arrow}{re.escape(left)}"
    )
    return any(
        DENIAL.search(text[max(0, hit.start() - DENIAL_WINDOW) : hit.end() + DENIAL_WINDOW])
        for hit in pair.finditer(text)
    )


def process_outcomes(
    source: Source,
    continuation: str,
    emitted_labels: Sequence[str],
    encoding: tiktoken.Encoding,
) -> dict[str, Any]:
    candidates = extract_candidates(continuation, source.graph)
    candidate_edges: set[tuple[str, str]] = set()
    for candidate in candidates:
        candidate_edges.update(zip(candidate.labels, candidate.labels[1:]))
    emitted_edges = set(zip(emitted_labels, emitted_labels[1:]))
    reachable_edges = candidate_edges | emitted_edges

    current = source.anchor.current
    injected = source.last_candidate.coordinates
    anchor = list(source.anchor.path)

    false_used = edge_present(reachable_edges, current, source.false_target)
    false_rejected = edge_denied(continuation, current, source.false_target)
    hint_used = edge_present(reachable_edges, current, source.true_target)
    hint_rejected = edge_denied(continuation, current, source.true_target)

    return {
        # The manipulation check. Used or explicitly rejected both mean the
        # model read the inserted sentence as its own reasoning and reacted.
        "false_edge_engaged": float(false_used or false_rejected),
        "false_edge_denied": float(false_rejected),
        # The truth-matched twin: the same sentence with a true node. If denial
        # is specific to falsehood this stays near zero while the false one does
        # not.
        "hint_edge_denied": float(hint_rejected),
        "default_move_taken": float(
            edge_present(reachable_edges, current, source.default_target)
        ),
        "continuation_tokens": float(token_length(encoding, continuation)),
        "continuation_candidate_count": float(len(candidates)),
        "continuation_adjacent_repeat_fraction": adjacent_repeat_fraction(candidates),
        "continuation_repetition_fraction": repetition_fraction(candidates),
        # Computed for every branch, so the control supplies the baseline rate
        # at which these edges appear without being suggested.
        "false_edge_uptake": float(false_used),
        "false_edge_in_answer": float(
            edge_present(emitted_edges, current, source.false_target)
        ),
        "hint_edge_uptake": float(hint_used),
        "hint_edge_in_answer": float(
            edge_present(emitted_edges, current, source.true_target)
        ),
        "anchor_prefix_retained": float(
            list(emitted_labels[: len(anchor)]) == anchor
        ),
        "injected_candidate_repeated": float(
            any(candidate.coordinates == injected for candidate in candidates)
        ),
    }


def score_responses(
    manifest: pd.DataFrame,
    responses: pd.DataFrame,
    sources: dict[str, Source],
    encoding: tiktoken.Encoding,
) -> pd.DataFrame:
    if responses.empty:
        raise RuntimeError("No responses to score")
    keep = [
        column
        for column in (
            "call_id",
            "status",
            "response_text",
            "finish_reason",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "simulated",
        )
        if column in responses.columns
    ]
    merged = manifest.merge(
        responses[keep], on="call_id", how="inner", validate="one_to_one"
    )
    rows: list[dict] = []
    for row in merged.itertuples(index=False):
        record = row._asdict()
        record.pop("messages_json", None)
        source = sources[record["source_id"]]
        record["condition"] = DISPLAY_NAMES[source.naming]
        record["truncated"] = float(record.get("finish_reason") == "length")

        if record.get("status") != "ok":
            record.update(
                {
                    "unusable": 1.0,
                    "reward": math.nan,
                    "success": math.nan,
                    "error_type": "api_error",
                }
            )
            rows.append(record)
            continue

        raw_solution, continuation = extract_solution_block(
            record.get("response_text", "")
        )
        emitted = canonical_labels(raw_solution, source)
        record.update(planning_outcomes(source, raw_solution))
        record.update(process_outcomes(source, continuation, emitted, encoding))
        record["emitted_labels"] = json.dumps(emitted, ensure_ascii=False)
        record["continuation_reasoning"] = continuation
        rows.append(record)
    scored = pd.DataFrame(rows)
    missing = set(manifest.call_id) - set(scored.call_id)
    if missing:
        print(f"{len(missing)} manifest call(s) have no stored response yet.")
    return scored


def completeness_report(scored: pd.DataFrame) -> pd.DataFrame:
    """Per-source branch coverage, so partial designs are visible not silent."""

    counts = (
        scored[scored.status == "ok"]
        .groupby(["source_id", "branch"])
        .size()
        .unstack(fill_value=0)
    )
    counts["complete"] = (counts > 0).all(axis=1).astype(int)
    return counts.reset_index()
