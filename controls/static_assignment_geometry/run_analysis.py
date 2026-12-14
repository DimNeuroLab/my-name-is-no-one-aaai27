#!/usr/bin/env python3
"""Does label-embedding geometry predict planning outcomes?

Usage
-----
    python run_analysis.py --results PATH/TO/trace_intervention/results \\
        --backend openai --outdir out

    # offline pipeline smoke test, produces no interpretable result
    python run_analysis.py --results ... --backend hash --allow-fake

What it does
------------
1. Reports how much label-set variation actually exists (the diagnostic that
   determines whether a set-level analysis is possible at all).
2. Embeds every label once, with caching.
3. Builds role-conditioned geometry features per graph.
4. Tests each feature against each outcome under a reassignment permutation
   null, with node count and planning depth controlled.
5. Repeats the whole thing on the Numeric condition as a placebo.

Permutation draws are shared across all feature/outcome tests, so the cost is
``iterations x n_graphs`` feature computations rather than one pass per test.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from labelgeom import embed as embed_mod
from labelgeom.extract import (
    label_set_is_determined_by_size,
    role_alphabetical_bias,
    label_set_table,
    load_continuation_outcomes,
    load_graph_views,
    load_source_features,
)
from labelgeom.features import (
    ALL_FEATURES,
    ROLE_FEATURES,
    SET_FEATURES,
    build_geometry,
    compute_features,
    degenerate_features,
    features_depending_on,
)
from labelgeom.stats import build_design, holm, ols, spearman

DECISION_ROLES = ("anchor_current", "true_target", "default_target", "false_target")

DEFAULT_OUTCOMES = (
    "archived_reward",
    "archived_success",
    "reward",
    "continuation_repetition_fraction",
    "continuation_adjacent_repeat_fraction",
    "continuation_candidate_count",
)

CONTINUATION_OUTCOMES = {
    "reward",
    "continuation_repetition_fraction",
    "continuation_adjacent_repeat_fraction",
    "continuation_candidate_count",
    "success",
    "unusable",
    "valid_path_ratio",
    "continuation_tokens",
}


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def build_condition_frame(
    results_dir: Path, naming: str, outcomes: tuple[str, ...], branches
) -> tuple[pd.DataFrame, dict]:
    """Per-graph outcome table for one representation."""

    source = load_source_features(results_dir)
    source = source[source.naming == naming].copy()
    if source.empty:
        raise ValueError(f"no sources for naming {naming!r}")

    frame = source.set_index("trial_id")
    condition_label = {"names_naming": "Names", "random_naming": "Numeric"}[naming]

    for outcome in outcomes:
        if outcome in CONTINUATION_OUTCOMES:
            cells = load_continuation_outcomes(results_dir, outcome, branches)
            cells = cells[cells.condition == condition_label]
            frame[outcome] = cells.set_index("trial_id")[outcome]
    return frame.reset_index(), {"condition": condition_label}


def build_geometries(views, embeddings, source_frame, naming):
    """One geometry per graph, carrying its decision-point labels."""

    decisions = {
        row.trial_id: {role: getattr(row, role) for role in DECISION_ROLES}
        for row in source_frame.itertuples()
    }
    geometries, trial_ids = [], []
    for trial_id in source_frame.trial_id:
        view = views[(trial_id, naming)]
        geometries.append(
            build_geometry(view, embeddings, decisions.get(trial_id, {}))
        )
        trial_ids.append(trial_id)
    return geometries, trial_ids


def feature_matrix(geometries, assignments=None) -> np.ndarray:
    rows = []
    for i, geometry in enumerate(geometries):
        assignment = None if assignments is None else assignments[i]
        values = compute_features(geometry, assignment)
        rows.append([values[name] for name in ALL_FEATURES])
    return np.asarray(rows, dtype=float)


# ---------------------------------------------------------------------------
# The study
# ---------------------------------------------------------------------------


def run_permutation_study(
    geometries,
    frame: pd.DataFrame,
    outcomes: tuple[str, ...],
    features: tuple[str, ...],
    iterations: int,
    seed: int,
    endogenous: dict[str, str] | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Test every feature against every outcome under one shared null."""

    controls = {
        "n_nodes": np.array([g.n_nodes for g in geometries], dtype=float),
        "depth_id": frame["depth_id"].to_numpy(dtype=float),
    }
    observed = feature_matrix(geometries)
    feature_index = {name: i for i, name in enumerate(ALL_FEATURES)}

    # A feature whose two roles are the same node in most graphs is not a weak
    # predictor, it is not a predictor at all. Detected rather than hardcoded.
    degenerate = degenerate_features(geometries)
    endogenous = dict(endogenous or {})
    blocked = {**endogenous, **degenerate}
    if blocked and verbose:
        for name, reason in sorted(blocked.items()):
            print(f"    excluding {name}: {reason}", file=sys.stderr)

    # Observed fits.
    records = []
    for outcome in outcomes:
        if outcome not in frame.columns:
            continue
        y = frame[outcome].to_numpy(dtype=float)
        for name in features:
            column = observed[:, feature_index[name]]
            ok = np.isfinite(y) & np.isfinite(column)
            for values in controls.values():
                ok &= np.isfinite(values)
            if ok.sum() < 8:
                records.append(
                    {
                        "outcome": outcome,
                        "feature": name,
                        "n": int(ok.sum()),
                        "beta": np.nan,
                        "se": np.nan,
                        "p_analytic": np.nan,
                        "note": "insufficient finite observations",
                    }
                )
                continue
            X, names = build_design(
                column[ok], {k: v[ok] for k, v in controls.items()}
            )
            fit = ols(y[ok], X, names)
            beta, se, p = fit.coefficient("feature")
            rho, rho_p = spearman(column, y)
            records.append(
                {
                    "outcome": outcome,
                    "feature": name,
                    "n": int(ok.sum()),
                    "beta": beta,
                    "se": se,
                    "p_analytic": p,
                    "r2": float(fit.r2),
                    "spearman_rho": rho,
                    "spearman_p": rho_p,
                    "note": "",
                }
            )
    result = pd.DataFrame(records)
    if result.empty:
        return result
    result["excluded_reason"] = result.feature.map(blocked).fillna("")

    # Shared permutation null.
    set_like = set(SET_FEATURES)
    rng = np.random.default_rng(seed)
    keys = [
        (row.outcome, row.feature)
        for row in result.itertuples()
        if np.isfinite(row.beta)
        and row.feature not in set_like
        and row.feature not in blocked
    ]
    null_betas: dict[tuple[str, str], list[float]] = {key: [] for key in keys}

    for iteration in range(iterations):
        assignments = [rng.permutation(g.assignment) for g in geometries]
        drawn = feature_matrix(geometries, assignments)
        for outcome, name in keys:
            y = frame[outcome].to_numpy(dtype=float)
            column = drawn[:, feature_index[name]]
            ok = np.isfinite(y) & np.isfinite(column)
            for values in controls.values():
                ok &= np.isfinite(values)
            if ok.sum() < 8:
                continue
            X, names = build_design(column[ok], {k: v[ok] for k, v in controls.items()})
            try:
                null_betas[(outcome, name)].append(ols(y[ok], X, names).coefficient("feature")[0])
            except (np.linalg.LinAlgError, ValueError):
                continue
        if verbose and iterations >= 20 and (iteration + 1) % max(1, iterations // 10) == 0:
            print(
                f"    permutation {iteration + 1}/{iterations}", file=sys.stderr, flush=True
            )

    p_perm, null_sd, draws = [], [], []
    for row in result.itertuples():
        key = (row.outcome, row.feature)
        if key not in null_betas or not null_betas[key]:
            p_perm.append(np.nan)
            null_sd.append(np.nan)
            draws.append(0)
            continue
        null = np.asarray(null_betas[key], dtype=float)
        extreme = int((np.abs(null) >= abs(row.beta)).sum())
        p_perm.append((extreme + 1) / (len(null) + 1))
        null_sd.append(float(null.std()))
        draws.append(len(null))
    result["p_permutation"] = p_perm
    result["null_sd"] = null_sd
    result["permutation_draws"] = draws

    # Holm within outcome, over the testable features only. A second,
    # stricter column corrects across every test in the condition, which is the
    # honest denominator when no single outcome was pre-registered.
    result["p_holm"] = np.nan
    permutable = result.feature.isin(ROLE_FEATURES) & (result.excluded_reason == "")
    for outcome, block in result[permutable].groupby("outcome"):
        result.loc[block.index, "p_holm"] = holm(block["p_permutation"].to_numpy())
    result["p_holm_global"] = np.nan
    block = result[permutable]
    result.loc[block.index, "p_holm_global"] = holm(block["p_permutation"].to_numpy())
    result["inference"] = np.where(
        permutable,
        "permutation (exact null)",
        np.where(
            result.excluded_reason != "",
            "excluded (" + result.excluded_reason.str.split(";").str[0] + ")",
            "descriptive only (size-confounded)",
        ),
    )
    return result


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def diagnose_label_sets(views) -> tuple[pd.DataFrame, dict]:
    table = label_set_table(views)
    verdict = {}
    for naming in sorted(table.naming.unique()):
        subset = table[table.naming == naming]
        verdict[naming] = {
            "graphs": int(len(subset)),
            "distinct_label_sets": int(subset.label_set.nunique()),
            "distinct_node_counts": int(subset.n_nodes.nunique()),
            "set_determined_by_size": label_set_is_determined_by_size(table, naming),
        }
    return table, verdict


def collinearity_report(geometries, frame) -> pd.DataFrame:
    observed = feature_matrix(geometries)
    n_nodes = np.array([g.n_nodes for g in geometries], dtype=float)
    rows = []
    for i, name in enumerate(ALL_FEATURES):
        rho, p = spearman(observed[:, i], n_nodes)
        column = observed[:, i]
        rows.append(
            {
                "feature": name,
                "family": "set" if name in SET_FEATURES else "role",
                "distinct_values": int(len(np.unique(column[np.isfinite(column)]))),
                "spearman_vs_n_nodes": rho,
                "p": p,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="trace_intervention/results directory",
    )
    parser.add_argument("--outdir", type=Path, default=Path("labelgeom_out"))
    parser.add_argument(
        "--backend", default=embed_mod.FAKE_BACKEND, choices=sorted(embed_mod.BACKENDS)
    )
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--template",
        default="{label}",
        help='what to embed, e.g. "a node called {label}"',
    )
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20_260_724)
    parser.add_argument(
        "--branches",
        default="none,control",
        help="comma-separated branches to average for continuation outcomes, "
        "or 'all'",
    )
    parser.add_argument(
        "--allow-fake",
        action="store_true",
        help="permit the semantics-free 'hash' backend to write results",
    )
    args = parser.parse_args(argv)

    if embed_mod.is_fake(args.backend) and not args.allow_fake:
        parser.error(
            "backend 'hash' produces semantics-free vectors and cannot support any "
            "claim. Pass --allow-fake to run it as a pipeline smoke test, or choose "
            "a real backend."
        )

    args.outdir.mkdir(parents=True, exist_ok=True)
    branches = None if args.branches == "all" else tuple(args.branches.split(","))

    manifest = args.results / "call_manifest.jsonl"
    if not manifest.exists():
        parser.error(f"{manifest} not found")

    print("[1/5] parsing graph definitions from the manifest", file=sys.stderr)
    views = load_graph_views(manifest)
    table, verdict = diagnose_label_sets(views)
    table.to_csv(args.outdir / "label_sets.csv", index=False)
    for naming, info in verdict.items():
        print(
            f"      {naming}: {info['graphs']} graphs, "
            f"{info['distinct_label_sets']} distinct label sets, "
            f"set determined by node count = {info['set_determined_by_size']}",
            file=sys.stderr,
        )

    print(f"[2/5] embedding labels via backend={args.backend}", file=sys.stderr)
    all_labels = sorted({label for view in views.values() for label in view.labels})
    embeddings = embed_mod.embed_labels(
        all_labels,
        backend=args.backend,
        model=args.model,
        cache_path=args.outdir / "embedding_cache.json",
        template=args.template,
    )
    print(f"      {len(embeddings)} labels embedded", file=sys.stderr)

    reports = []
    for naming in ("names_naming", "random_naming"):
        label = {"names_naming": "Names", "random_naming": "Numeric (placebo)"}[naming]
        print(f"[3/5] building geometries: {label}", file=sys.stderr)
        frame, _ = build_condition_frame(
            args.results, naming, DEFAULT_OUTCOMES, branches
        )
        geometries, _ = build_geometries(views, embeddings, frame, naming)

        # Roles chosen by a rule that sorts on the label string are not fixed
        # under relabelling, so the permutation null does not apply to any
        # feature that touches them.
        source_all = load_source_features(args.results)
        bias = role_alphabetical_bias(views, source_all, naming)
        endogenous_roles = [
            role for role, info in bias.items() if info["ks_p"] < 0.01
        ]
        pd.DataFrame(
            [{"condition": label, "role": r, **info} for r, info in bias.items()]
        ).to_csv(args.outdir / f"role_bias_{naming}.csv", index=False)
        endogenous = {
            name: (
                "selection of "
                + "/".join(endogenous_roles)
                + " depends on the label strings (alphabetical tie-break), so the "
                "reassignment null is mis-specified for this feature"
            )
            for name in features_depending_on(endogenous_roles)
        }
        for role in endogenous_roles:
            print(
                f"      endogenous role: {role} "
                f"(mean alphabetical percentile {bias[role]['mean_percentile']:.2f}, "
                f"KS p={bias[role]['ks_p']:.1e})",
                file=sys.stderr,
            )

        collinearity = collinearity_report(geometries, frame)
        collinearity.insert(0, "condition", label)
        collinearity.to_csv(
            args.outdir / f"collinearity_{naming}.csv", index=False
        )

        print(
            f"[4/5] permutation study: {label} "
            f"({args.iterations} draws x {len(geometries)} graphs)",
            file=sys.stderr,
        )
        result = run_permutation_study(
            geometries,
            frame,
            DEFAULT_OUTCOMES,
            ALL_FEATURES,
            iterations=args.iterations,
            seed=args.seed,
            endogenous=endogenous,
        )
        result.insert(0, "condition", label)
        result.insert(1, "backend", args.backend)
        result.insert(2, "embedding_model", args.model or embed_mod.DEFAULT_MODELS[args.backend])
        reports.append(result)

        features_out = pd.DataFrame(
            feature_matrix(geometries), columns=list(ALL_FEATURES)
        )
        features_out.insert(0, "trial_id", frame.trial_id.to_numpy())
        features_out.insert(1, "condition", label)
        features_out["n_nodes"] = [g.n_nodes for g in geometries]
        for outcome in DEFAULT_OUTCOMES:
            if outcome in frame.columns:
                features_out[outcome] = frame[outcome].to_numpy()
        features_out.to_csv(args.outdir / f"features_{naming}.csv", index=False)

    print("[5/5] writing results", file=sys.stderr)
    combined = pd.concat(reports, ignore_index=True)
    combined.to_csv(args.outdir / "regression_results.csv", index=False)

    if embed_mod.is_fake(args.backend):
        banner = (
            "\n"
            + "=" * 72
            + "\nSMOKE TEST ONLY - backend 'hash' has no semantics.\n"
            "Every number below is noise. Re-run with --backend openai|voyage|sentence.\n"
            + "=" * 72
        )
        print(banner)

    role = combined[combined.feature.isin(ROLE_FEATURES)].copy()
    top = role.sort_values("p_permutation").head(15)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\nStrongest role-conditioned associations (by permutation p):")
        print(
            top[
                [
                    "condition",
                    "outcome",
                    "feature",
                    "n",
                    "beta",
                    "p_permutation",
                    "p_holm",
                    "p_holm_global",
                ]
            ].to_string(index=False)
        )
    print(f"\nWrote outputs to {args.outdir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
