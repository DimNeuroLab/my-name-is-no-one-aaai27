#!/usr/bin/env python3
"""Correctness checks for the label-geometry pipeline.

Three things are checked, in increasing order of importance:

1. **Parsing.** Both graph serializations recover a graph, no graph comes out
   edgeless, and the Numeric and Names renderings of each trial are isomorphic.
   The isomorphism check is the strong one: structure is recovered from two
   unrelated text formats and has to agree.

2. **Permutation invariance.** Set-level features must be exactly invariant
   under reassignment and role-level features must not be. If a "role" feature
   turned out to be invariant it would be silently untestable.

3. **Null calibration.** With a semantics-free embedder and a randomly drawn
   "observed" assignment, the permutation p-values must be uniform. This is the
   check that the inference is honest: a miscalibrated null would manufacture
   significance out of graph size or structure.

Run:  python validate.py --results PATH/TO/results
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy import stats as sps

from labelgeom.embed import embed_labels
from labelgeom.extract import load_graph_views, load_source_features
from labelgeom.features import (
    ROLE_FEATURES,
    SET_FEATURES,
    build_geometry,
    compute_features,
    degenerate_features,
)
from labelgeom.stats import build_design, ols

DECISION_ROLES = ("anchor_current", "true_target", "default_target", "false_target")


def _load(results: Path, naming: str = "names_naming"):
    views = load_graph_views(results / "call_manifest.jsonl")
    source = load_source_features(results)
    source = source[source.naming == naming]
    labels = sorted({label for view in views.values() for label in view.labels})
    embeddings = embed_labels(labels, backend="hash")
    geometries = []
    for row in source.itertuples():
        decision = {role: getattr(row, role) for role in DECISION_ROLES}
        geometries.append(build_geometry(views[(row.trial_id, naming)], embeddings, decision))
    return views, source, geometries


def check_parsing(views) -> list[str]:
    import networkx as nx

    failures = []
    if len(views) == 0:
        return ["no graph views parsed"]

    edgeless = [key for key, view in views.items() if len(view.edges) == 0]
    if edgeless:
        failures.append(f"{len(edgeless)} graphs parsed with zero edges")

    for key, view in views.items():
        for label, neighbours in view.adjacency.items():
            for other in neighbours:
                if label not in view.adjacency.get(other, ()):
                    failures.append(f"{key}: adjacency not symmetric at {label}-{other}")
                    break

    trials = {key[0] for key in views}
    mismatched = []
    for trial in trials:
        try:
            a, b = views[(trial, "random_naming")], views[(trial, "names_naming")]
        except KeyError:
            continue
        Ga, Gb = nx.Graph(), nx.Graph()
        Ga.add_nodes_from(a.labels)
        Ga.add_edges_from(a.edges)
        Gb.add_nodes_from(b.labels)
        Gb.add_edges_from(b.edges)
        if not nx.is_isomorphic(Ga, Gb):
            mismatched.append(trial)
    if mismatched:
        failures.append(
            f"{len(mismatched)}/{len(trials)} trials: Numeric and Names graphs "
            "are not isomorphic, so at least one serialization mis-parsed"
        )
    return failures


def check_invariance(geometries, n_draws: int = 25) -> list[str]:
    failures = []
    rng = np.random.default_rng(11)
    geometry = geometries[0]
    base = compute_features(geometry)
    moved = {name: 0 for name in ROLE_FEATURES}
    for _ in range(n_draws):
        drawn = compute_features(geometry, rng.permutation(geometry.assignment))
        for name in SET_FEATURES:
            if not np.allclose(base[name], drawn[name], equal_nan=True):
                failures.append(f"set feature {name} changed under reassignment")
        for name in ROLE_FEATURES:
            if not np.allclose(base[name], drawn[name], equal_nan=True):
                moved[name] += 1
    # A role feature that never moves is expected for structurally degenerate
    # comparisons. That is fine as long as the runtime detector catches it and
    # keeps it out of the tested family; it is a failure only if it slips past.
    stuck = [
        name for name, count in moved.items() if count == 0 and np.isfinite(base[name])
    ]
    detected = degenerate_features(geometries)
    missed = sorted(set(stuck) - set(detected))
    if missed:
        failures.append(
            f"role features constant under reassignment but NOT auto-excluded: {missed}"
        )
    return sorted(set(failures)), detected


def check_calibration(
    geometries,
    source,
    feature_names=("edge_gap", "reward_clumping", "current_neighbourhood_mean_cos"),
    pool_size: int = 400,
    replicates: int = 250,
    null_size: int = 150,
    seed: int = 7,
) -> tuple[list[str], dict]:
    """P-values must be uniform when the 'observed' assignment is itself random."""

    rng = np.random.default_rng(seed)
    order = list(ROLE_FEATURES)
    index = {name: i for i, name in enumerate(order)}

    pool = np.empty((pool_size, len(geometries), len(order)), dtype=float)
    for draw in range(pool_size):
        for g_i, geometry in enumerate(geometries):
            values = compute_features(geometry, rng.permutation(geometry.assignment))
            pool[draw, g_i] = [values[name] for name in order]

    y = source["archived_reward"].to_numpy(dtype=float)
    controls = {
        "n_nodes": np.array([g.n_nodes for g in geometries], dtype=float),
        "depth_id": source["depth_id"].to_numpy(dtype=float),
    }

    failures, report = [], {}
    for name in feature_names:
        col = index[name]
        pvalues = []
        for _ in range(replicates):
            picks = rng.choice(pool_size, size=null_size + 1, replace=False)
            observed = pool[picks[0], :, col]
            ok = np.isfinite(y) & np.isfinite(observed)
            for values in controls.values():
                ok &= np.isfinite(values)
            if ok.sum() < 8:
                continue
            X, names = build_design(observed[ok], {k: v[ok] for k, v in controls.items()})
            beta = ols(y[ok], X, names).coefficient("feature")[0]
            null = []
            for pick in picks[1:]:
                drawn = pool[pick, :, col]
                ok2 = np.isfinite(y) & np.isfinite(drawn)
                for values in controls.values():
                    ok2 &= np.isfinite(values)
                if ok2.sum() < 8:
                    continue
                X2, names2 = build_design(
                    drawn[ok2], {k: v[ok2] for k, v in controls.items()}
                )
                null.append(ols(y[ok2], X2, names2).coefficient("feature")[0])
            if not null:
                continue
            null = np.asarray(null)
            pvalues.append((int((np.abs(null) >= abs(beta)).sum()) + 1) / (len(null) + 1))
        if len(pvalues) < 30:
            failures.append(f"{name}: too few calibration replicates")
            continue
        pvalues = np.asarray(pvalues)
        ks = sps.kstest(pvalues, "uniform")
        rate05 = float((pvalues <= 0.05).mean())
        report[name] = {
            "ks_p": float(ks.pvalue),
            "false_positive_rate_at_05": rate05,
            "replicates": len(pvalues),
        }
        if ks.pvalue < 0.001:
            failures.append(
                f"{name}: permutation p-values are not uniform (KS p={ks.pvalue:.2g})"
            )
        if rate05 > 0.15:
            failures.append(
                f"{name}: false positive rate {rate05:.3f} at alpha=.05 is too high"
            )
    return failures, report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--quick", action="store_true", help="skip calibration")
    args = parser.parse_args(argv)

    views, source, geometries = _load(args.results)
    all_failures = []

    print("[1/3] parsing")
    failures = check_parsing(views)
    print("      " + ("OK" if not failures else "\n      ".join(failures)))
    all_failures += failures

    print("[2/3] permutation invariance")
    failures, detected = check_invariance(geometries)
    for name, reason in sorted(detected.items()):
        print(f"      note: {name} auto-excluded - {reason}")
    print("      " + ("OK" if not failures else "\n      ".join(failures)))
    all_failures += failures

    if args.quick:
        print("[3/3] calibration SKIPPED (--quick)")
    else:
        print("[3/3] null calibration (this takes a minute)")
        failures, report = check_calibration(geometries, source)
        for name, info in report.items():
            print(
                f"      {name}: KS p={info['ks_p']:.3f}, "
                f"FPR@.05={info['false_positive_rate_at_05']:.3f} "
                f"({info['replicates']} replicates)"
            )
        print("      " + ("OK" if not failures else "\n      ".join(failures)))
        all_failures += failures

    print()
    if all_failures:
        print(f"FAILED: {len(all_failures)} problem(s)")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
