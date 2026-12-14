#!/usr/bin/env python3
"""Offline tests. No network, no API key.

The measures have to be checked against cases whose answer is known by
construction, because a plausible-looking number from a silently mis-aligned
token stream is indistinguishable from a real one. The important test is
``test_adjacency_mass_recovers_bias``: data is fabricated with a known share of
probability on legal moves, and the measure has to read that share back.
"""

from __future__ import annotations

import math
import sys

from logprobs.align import find_label_hits, label_pattern, token_spans
from logprobs.measures import measure_completion, measure_position, summarise
from logprobs.tokenization import LabelResolver, collision_report

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name} {detail}")
        FAILURES.append(name)


def entry(token: str, prob: float, alternatives: dict[str, float]) -> dict:
    return {
        "token": token,
        "logprob": math.log(prob),
        "top_logprobs": [
            {"token": t, "logprob": math.log(max(p, 1e-12))}
            for t, p in sorted(alternatives.items(), key=lambda kv: -kv[1])
        ],
    }


def test_alignment() -> None:
    print("token/char alignment")
    tokens = ["The", " path", " goes", " Alexander", " ->", " Grace", "."]
    spans, text = token_spans(tokens)
    check("reconstructs text", text == "The path goes Alexander -> Grace.")
    check("spans are contiguous", all(
        spans[i].end == spans[i + 1].start for i in range(len(spans) - 1)))

    hits, _ = find_label_hits(tokens, ["Alexander", "Grace", "Henry"])
    check("finds both labels", [h.label for h in hits] == ["Alexander", "Grace"])
    check("maps to right token", tokens[hits[0].first_token_index] == " Alexander")
    check("tags route step", hits[1].in_route and hits[1].prev_label == "Alexander")
    check("first label not a route step", not hits[0].in_route)


def test_multibyte_offsets() -> None:
    print("multi-byte safety")
    tokens = ["Path", " —", " Grace", " →", " Henry"]
    hits, text = find_label_hits(tokens, ["Grace", "Henry"])
    check("finds labels past multi-byte chars",
          [h.label for h in hits] == ["Grace", "Henry"])
    check("unicode arrow counts as route", hits[1].in_route,
          f"prev={hits[1].prev_label}")


def test_longest_match() -> None:
    print("longest-first matching")
    pattern = label_pattern(["2", "23", "234"])
    check("matches longest numeric label",
          pattern.search("go to 234 next").group(0) == "234")
    hits, _ = find_label_hits(["go", " 23", " ->", " 2", "."], ["2", "23"])
    check("distinguishes 23 from 2", [h.label for h in hits] == ["23", "2"])


def test_resolver() -> None:
    print("label resolution")
    resolver = LabelResolver.build(["Elijah", "Elizabeth", "Grace"])
    check("leading space stripped", resolver.resolve(" Grace") == frozenset({"Grace"}))
    check("shared prefix is ambiguous",
          resolver.resolve("Eli") == frozenset({"Elijah", "Elizabeth"}))
    check("non-label rejected", resolver.resolve(" the") == frozenset())
    check("case insensitive", resolver.resolve("grace") == frozenset({"Grace"}))


def test_collision_report() -> None:
    print("collision diagnostics")
    names = collision_report(["Elijah", "Elizabeth", "Emily", "Grace", "Grayson"])
    digits = collision_report([str(i) for i in range(24)])
    check("names collide at prefix 2", names["prefix2_ambiguous_fraction"] > 0.5)
    check("digits look clean at fixed prefix 2",
          digits["prefix2_ambiguous_fraction"] == 0.0)
    # The exact measure must catch what the fixed-length one misses: every
    # single digit is a live prefix of the two-digit nodes.
    check("digits DO carry proper-prefix ambiguity",
          digits["proper_prefix_fraction"] > 0.0,
          f"got {digits['proper_prefix_fraction']:.3f}")
    check("names have no proper-prefix ambiguity",
          names["proper_prefix_fraction"] == 0.0)


def test_exact_resolver_fixes_numeric_split() -> None:
    """The one-sided artifact: string prefixes shatter committed digit tokens.

    Under o200k_base a digit run of up to three characters is a single token,
    so ' 1' is a finished emission of node 1. The prefix rule instead treats it
    as a live prefix of 10-19 and divides the mass eleven ways. Names have no
    proper-prefix relations, so only the Numeric arm is damaged, which is
    enough to invert the primary comparison.
    """

    print("exact vs prefix resolution")
    labels = [str(i) for i in range(24)]
    first_tokens = {l: " " + l for l in labels}  # mock o200k digit grouping
    adjacency = {"prev": ["1", "5", "7"]}
    item = entry(" 1", 0.9, {" 1": 0.9, " 5": 0.07, " 7": 0.03})

    prefix = measure_position(item, "1", 0, LabelResolver.build(labels),
                              adjacency, in_route=True, prev_label="prev")
    exact = measure_position(item, "1", 0,
                             LabelResolver.build(labels, first_tokens=first_tokens),
                             adjacency, in_route=True, prev_label="prev")

    check("prefix rule shatters a committed token", prefix.n_node_candidates > 10,
          f"got {prefix.n_node_candidates}")
    check("prefix rule deflates adjacency_mass", prefix.adjacency_mass < 0.3,
          f"got {prefix.adjacency_mass:.3f}")
    check("exact rule recovers adjacency_mass",
          abs(exact.adjacency_mass - 1.0) < 1e-9, f"got {exact.adjacency_mass:.3f}")
    check("exact rule recovers candidate count", exact.n_node_candidates == 3)
    check("exact rule collapses entropy", exact.node_entropy < prefix.node_entropy / 3)
    check("modes are labelled",
          LabelResolver.build(labels).mode == "prefix"
          and LabelResolver.build(labels, first_tokens=first_tokens).mode == "exact")


def test_exact_resolver_leaves_names_alone() -> None:
    """The fix must not change the Names arm, and must keep real collisions."""

    print("names unaffected by resolver mode")
    names = ["Alexander", "Grace", "Henry", "Elijah", "Elizabeth"]
    # Elijah and Elizabeth genuinely share a first token.
    first = {"Alexander": " Alexander", "Grace": " Grace", "Henry": " Henry",
             "Elijah": " Eli", "Elizabeth": " Eli"}
    adjacency = {"prev": ["Grace", "Henry"]}
    item = entry(" Grace", 0.9, {" Grace": 0.9, " Henry": 0.1})

    prefix = measure_position(item, "Grace", 0, LabelResolver.build(names),
                              adjacency, in_route=True, prev_label="prev")
    exact = measure_position(item, "Grace", 0,
                             LabelResolver.build(names, first_tokens=first),
                             adjacency, in_route=True, prev_label="prev")
    check("names adjacency_mass unchanged",
          abs(prefix.adjacency_mass - exact.adjacency_mass) < 1e-9)
    check("names entropy unchanged",
          abs(prefix.node_entropy - exact.node_entropy) < 1e-9)
    check("genuine shared first token still ambiguous",
          LabelResolver.build(names, first_tokens=first).resolve(" Eli")
          == frozenset({"Elijah", "Elizabeth"}))


def test_first_token_space_split() -> None:
    """The second bug: the leading space is not always merged into the token.

    o200k keeps the space separate before digit runs, so " 13" encodes as
    [" ", "13"]. Taking the first token blindly yields a bare space, whose
    normalised key is empty, and every numeric label resolves to nothing --
    producing an all-zero arm rather than an error.
    """

    print("first-token extraction")
    labels = [str(i) for i in range(24)]
    broken = {l: " " for l in labels}     # what blind pieces[:1] returned
    fixed = {l: l for l in labels}        # first content-bearing token

    r_broken = LabelResolver.build(labels, first_tokens=broken)
    r_fixed = LabelResolver.build(labels, first_tokens=fixed)
    check("space-only first token resolves nothing",
          r_broken.resolve(" 13") == frozenset())
    check("fixed resolves with leading space", r_fixed.resolve(" 13") == frozenset({"13"}))
    check("fixed resolves without leading space", r_fixed.resolve("13") == frozenset({"13"}))


def test_resolution_guard() -> None:
    """A collapsed condition must abort the report, not be published."""

    print("resolution guard")
    import pandas as pd
    from run_logprobs import check_resolution

    healthy = pd.DataFrame({"condition": ["Names"] * 3 + ["Numeric"] * 3,
                            "mean_node_mass": [0.9, 0.88, 0.91, 0.95, 0.93, 0.94]})
    collapsed = pd.DataFrame({"condition": ["Names"] * 3 + ["Numeric"] * 3,
                              "mean_node_mass": [0.9, 0.88, 0.91, 0.0, 0.0, 0.0]})
    check("healthy data passes", check_resolution(healthy) == [])
    problems = check_resolution(collapsed)
    check("collapsed arm is caught", len(problems) == 1, f"got {problems}")
    check("names the failing condition",
          bool(problems) and problems[0].startswith("Numeric"))


def test_adjacency_mass_recovers_bias() -> None:
    """The core check: put a known share on legal moves, read it back."""

    print("adjacency mass")
    adjacency = {"A": ["B", "C"], "B": ["A"], "C": ["A"], "D": []}
    resolver = LabelResolver.build(["A", "B", "C", "D"])
    # 0.6 + 0.2 on legal moves (B, C), 0.2 on illegal (D) => 0.8 of node mass.
    item = entry(" B", 0.6, {" B": 0.6, " C": 0.2, " D": 0.2})
    measured = measure_position(item, "B", 0, resolver, adjacency,
                                in_route=True, prev_label="A")
    check("adjacency_mass correct",
          abs(measured.adjacency_mass - 0.8) < 1e-9,
          f"got {measured.adjacency_mass:.4f}")
    check("node_mass correct", abs(measured.node_mass - 1.0) < 1e-9)
    check("top1 is adjacent", measured.top1_is_adjacent)
    check("emitted rank is 1", measured.emitted_rank == 1)
    check("n_legal_moves correct", measured.n_legal_moves == 2)

    illegal = entry(" D", 0.7, {" D": 0.7, " B": 0.3})
    measured = measure_position(illegal, "D", 0, resolver, adjacency,
                                in_route=True, prev_label="A")
    check("illegal emission detected", not measured.emitted_is_adjacent)
    check("adjacency_mass drops", abs(measured.adjacency_mass - 0.3) < 1e-9,
          f"got {measured.adjacency_mass:.4f}")


def test_non_label_mass_excluded() -> None:
    print("non-label mass")
    adjacency = {"A": ["B"], "B": []}
    resolver = LabelResolver.build(["A", "B"])
    # Half the mass is ordinary prose and must not count as node mass.
    item = entry(" B", 0.5, {" B": 0.5, " then": 0.3, " next": 0.2})
    measured = measure_position(item, "B", 0, resolver, adjacency,
                                in_route=True, prev_label="A")
    check("node_mass excludes prose", abs(measured.node_mass - 0.5) < 1e-9,
          f"got {measured.node_mass:.4f}")
    check("adjacency_mass is renormalised", abs(measured.adjacency_mass - 1.0) < 1e-9)


def test_entropy_and_coverage() -> None:
    print("entropy and coverage")
    adjacency = {"A": ["B", "C"]}
    resolver = LabelResolver.build(["A", "B", "C"])
    flat = entry(" B", 1 / 3, {" B": 1 / 3, " C": 1 / 3, " A": 1 / 3})
    peaked = entry(" B", 0.98, {" B": 0.98, " C": 0.01, " A": 0.01})
    flat_m = measure_position(flat, "B", 0, resolver, adjacency, True, "A")
    peak_m = measure_position(peaked, "B", 0, resolver, adjacency, True, "A")
    check("flat entropy > peaked", flat_m.node_entropy > peak_m.node_entropy)
    check("flat entropy ~ log 3", abs(flat_m.node_entropy - math.log(3)) < 1e-6)
    check("coverage near 1", abs(flat_m.coverage - 1.0) < 1e-6)

    truncated = entry(" B", 0.3, {" B": 0.3, " C": 0.2})
    trunc_m = measure_position(truncated, "B", 0, resolver, adjacency, True, "A")
    check("low coverage detected", trunc_m.coverage < 0.6)
    kept = summarise([flat_m, trunc_m], min_coverage=0.9)
    check("low-coverage position excluded from entropy",
          abs(kept["mean_node_entropy"] - flat_m.node_entropy) < 1e-9)
    check("but counted in position total", kept["n_label_positions"] == 2)


def test_end_to_end() -> None:
    print("end to end")
    adjacency = {"A": ["B"], "B": ["C"], "C": []}
    content = [
        entry("Plan", 0.9, {"Plan": 0.9}),
        entry(" A", 0.8, {" A": 0.8, " B": 0.2}),
        entry(" ->", 0.95, {" ->": 0.95}),
        entry(" B", 0.7, {" B": 0.7, " C": 0.3}),
        entry(" ->", 0.95, {" ->": 0.95}),
        entry(" C", 0.6, {" C": 0.6, " A": 0.4}),
    ]
    measured = measure_completion(content, ["A", "B", "C"], adjacency)
    check("three label positions", len(measured) == 3)
    check("two route steps", sum(1 for m in measured if m.in_route) == 2)
    summary = summarise(measured)
    check("route count in summary", summary["n_route_positions"] == 2)
    check("adjacency mass finite", summary["mean_adjacency_mass"] == summary["mean_adjacency_mass"])


def main() -> int:
    for test in (
        test_alignment,
        test_multibyte_offsets,
        test_longest_match,
        test_resolver,
        test_collision_report,
        test_exact_resolver_fixes_numeric_split,
        test_exact_resolver_leaves_names_alone,
        test_first_token_space_split,
        test_resolution_guard,
        test_adjacency_mass_recovers_bias,
        test_non_label_mass_excluded,
        test_entropy_and_coverage,
        test_end_to_end,
    ):
        test()
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} -> {FAILURES}")
        return 1
    print("All tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
