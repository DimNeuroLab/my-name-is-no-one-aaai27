from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM


_WORKER_DATA: pd.DataFrame | None = None
_WORKER_FORMULAS: dict[str, str] = {}
_WORKER_SMALL_SET: str = ""
_WORKER_LARGE_SET: str = ""
_WORKER_SMALL_ITEMS: tuple[str, ...] = ()
_WORKER_LARGE_ITEMS: tuple[str, ...] = ()
_WORKER_SAMPLE_SIZE: int = 0
_WORKER_SEED: int = 42
_WORKER_MODE: str = "balanced_subset"
_WORKER_OUTCOME: str = "planning_decision_correct"
_WORKER_COMPLETED_PAIRS: frozenset[tuple[int, str]] = frozenset()


def _normalise_item(value: object) -> str:
    if pd.isna(value):
        return "<missing>"
    if isinstance(value, (int, float, np.integer, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _init_worker(
    data: pd.DataFrame,
    formulas: dict[str, str],
    small_set: str,
    large_set: str,
    small_items: tuple[str, ...],
    large_items: tuple[str, ...],
    sample_size: int,
    seed: int,
    mode: str,
    outcome: str,
    completed_pairs: frozenset[tuple[int, str]],
) -> None:
    global _WORKER_DATA, _WORKER_FORMULAS, _WORKER_SMALL_SET, _WORKER_LARGE_SET
    global _WORKER_SMALL_ITEMS, _WORKER_LARGE_ITEMS, _WORKER_SAMPLE_SIZE
    global _WORKER_SEED, _WORKER_MODE, _WORKER_OUTCOME, _WORKER_COMPLETED_PAIRS
    _WORKER_DATA = data
    _WORKER_FORMULAS = formulas
    _WORKER_SMALL_SET = small_set
    _WORKER_LARGE_SET = large_set
    _WORKER_SMALL_ITEMS = small_items
    _WORKER_LARGE_ITEMS = large_items
    _WORKER_SAMPLE_SIZE = sample_size
    _WORKER_SEED = seed
    _WORKER_MODE = mode
    _WORKER_OUTCOME = outcome
    _WORKER_COMPLETED_PAIRS = completed_pairs



def _materialise_derived_terms(
    frame: pd.DataFrame, formulas: Iterable[str]
) -> pd.DataFrame:
    """Create deterministic derived columns referenced by saved v11.2 formulas.

    The multidimensional fitter creates interaction terms inside each fit, so they
    are not necessarily present in ``multidimensional_common_sample.csv``. The
    bootstrap reuses the saved formulas and must reconstruct those columns before
    Patsy evaluates the formula.
    """
    data = frame.copy()
    formula_text = " ".join(str(value) for value in formulas)
    if "z_shift_x_generic_spread" in formula_text:
        required = {"z_centroid_shift", "z_generic_spread"}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(
                "Cannot reconstruct z_shift_x_generic_spread; missing "
                + ", ".join(sorted(missing))
            )
        data["z_shift_x_generic_spread"] = (
            pd.to_numeric(data["z_centroid_shift"], errors="coerce")
            * pd.to_numeric(data["z_generic_spread"], errors="coerce")
        )
    return data

def _expanded_cluster_sample(
    frame: pd.DataFrame,
    semantic_set: str,
    sampled_items: Sequence[str],
) -> pd.DataFrame:
    """Resample item clusters with replacement and give copies unique item IDs."""
    pieces: list[pd.DataFrame] = []
    source = frame[frame["set"].eq(semantic_set)]
    for draw_index, item_key in enumerate(sampled_items):
        part = source[source["item_key"].eq(item_key)].copy()
        if part.empty:
            continue
        part["bootstrap_source_item_key"] = item_key
        part["item_key"] = (
            semantic_set + "::boot" + str(draw_index) + "::" + part["item"].astype(str)
        )
        pieces.append(part)
    return pd.concat(pieces, ignore_index=True, sort=False) if pieces else pd.DataFrame()


def _sample_replicate(replicate: int) -> tuple[pd.DataFrame, list[str], list[str]]:
    if _WORKER_DATA is None:
        raise RuntimeError("Bootstrap worker was not initialised.")
    rng = np.random.default_rng(_WORKER_SEED + 1_000_003 * int(replicate))
    if _WORKER_MODE == "balanced_subset":
        small_selected = list(_WORKER_SMALL_ITEMS)
        large_selected = rng.choice(
            np.asarray(_WORKER_LARGE_ITEMS, dtype=object),
            size=_WORKER_SAMPLE_SIZE,
            replace=False,
        ).tolist()
        selected = set(small_selected) | set(large_selected)
        sample = _WORKER_DATA[_WORKER_DATA["item_key"].isin(selected)].copy()
        return sample, small_selected, large_selected

    if _WORKER_MODE == "balanced_cluster_bootstrap":
        small_selected = rng.choice(
            np.asarray(_WORKER_SMALL_ITEMS, dtype=object),
            size=_WORKER_SAMPLE_SIZE,
            replace=True,
        ).tolist()
        large_selected = rng.choice(
            np.asarray(_WORKER_LARGE_ITEMS, dtype=object),
            size=_WORKER_SAMPLE_SIZE,
            replace=True,
        ).tolist()
        small = _expanded_cluster_sample(_WORKER_DATA, _WORKER_SMALL_SET, small_selected)
        large = _expanded_cluster_sample(_WORKER_DATA, _WORKER_LARGE_SET, large_selected)
        return pd.concat([small, large], ignore_index=True, sort=False), small_selected, large_selected

    raise ValueError(f"Unknown sampling mode: {_WORKER_MODE}")


def _fit_replicate(replicate: int) -> dict[str, object]:
    sample, small_selected, large_selected = _sample_replicate(replicate)
    sample = _materialise_derived_terms(sample, _WORKER_FORMULAS.values())
    base: dict[str, object] = {
        "replicate": int(replicate),
        "sampling_mode": _WORKER_MODE,
        "small_set": _WORKER_SMALL_SET,
        "large_set": _WORKER_LARGE_SET,
        "small_items_drawn": "|".join(small_selected),
        "large_items_drawn": "|".join(large_selected),
        "n_rows": int(len(sample)),
        "n_small_items": int(len(set(small_selected))),
        "n_large_items": int(len(set(large_selected))),
        "small_item_draws": int(len(small_selected)),
        "large_item_draws": int(len(large_selected)),
        "event_rate": float(pd.to_numeric(sample[_WORKER_OUTCOME], errors="coerce").mean()),
    }
    rows: list[dict[str, object]] = []
    vc = {
        "item": "0 + C(item_key)",
        "graph": "0 + C(graph_key)",
        "condition": "0 + C(analysis_condition)",
    }
    for model_name, formula in _WORKER_FORMULAS.items():
        if (int(replicate), str(model_name)) in _WORKER_COMPLETED_PAIRS:
            continue
        row = {**base, "model": model_name, "formula": formula}
        try:
            model = BinomialBayesMixedGLM.from_formula(formula, vc, sample, vcp_p=1, fe_p=2)
            result = model.fit_vb()
            if "z_task_context_spread" not in model.exog_names:
                raise ValueError("z_task_context_spread is absent from the fitted formula.")
            index = model.exog_names.index("z_task_context_spread")
            estimate = float(result.fe_mean[index])
            sd = float(result.fe_sd[index])
            low = estimate - 1.96 * sd
            high = estimate + 1.96 * sd
            optim = getattr(result, "optim_retvals", {}) or {}
            row.update({
                "status": "ok" if bool(optim.get("success", True)) else "optimisation_warning",
                "posterior_mean": estimate,
                "posterior_sd": sd,
                "credible_95_low": low,
                "credible_95_high": high,
                "odds_ratio": float(math.exp(estimate)),
                "odds_ratio_95_low": float(math.exp(low)),
                "odds_ratio_95_high": float(math.exp(high)),
                "interval_below_zero": bool(high < 0),
                "negative_effect": bool(estimate < 0),
                "optim_message": str(optim.get("message", "")),
            })
        except Exception as exc:
            row.update({
                "status": f"fit_error:{type(exc).__name__}",
                "error": str(exc),
                "posterior_mean": np.nan,
                "posterior_sd": np.nan,
                "credible_95_low": np.nan,
                "credible_95_high": np.nan,
                "odds_ratio": np.nan,
                "odds_ratio_95_low": np.nan,
                "odds_ratio_95_high": np.nan,
                "interval_below_zero": False,
                "negative_effect": False,
            })
        rows.append(row)
    return {"rows": rows}


def _summarise(results: pd.DataFrame, requested_repetitions: int) -> pd.DataFrame:
    summaries: list[dict[str, object]] = []
    for model_name, group in results.groupby("model", sort=False):
        good = group[group["status"].isin(["ok", "optimisation_warning"])].copy()
        values = pd.to_numeric(good["posterior_mean"], errors="coerce").dropna()
        odds = pd.to_numeric(good["odds_ratio"], errors="coerce").dropna()
        summaries.append({
            "model": model_name,
            "requested_repetitions": int(requested_repetitions),
            "completed_rows": int(len(group)),
            "successful_fits": int(len(good)),
            "fit_success_fraction": float(len(good) / requested_repetitions) if requested_repetitions else np.nan,
            "mean_posterior_mean": float(values.mean()) if len(values) else np.nan,
            "sd_across_replicates": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
            "median_posterior_mean": float(values.median()) if len(values) else np.nan,
            "q025_posterior_mean": float(values.quantile(0.025)) if len(values) else np.nan,
            "q05_posterior_mean": float(values.quantile(0.05)) if len(values) else np.nan,
            "q95_posterior_mean": float(values.quantile(0.95)) if len(values) else np.nan,
            "q975_posterior_mean": float(values.quantile(0.975)) if len(values) else np.nan,
            "median_odds_ratio": float(odds.median()) if len(odds) else np.nan,
            "q025_odds_ratio": float(odds.quantile(0.025)) if len(odds) else np.nan,
            "q975_odds_ratio": float(odds.quantile(0.975)) if len(odds) else np.nan,
            "fraction_negative": float(good["negative_effect"].astype(float).mean()) if len(good) else np.nan,
            "fraction_interval_below_zero": float(good["interval_below_zero"].astype(float).mean()) if len(good) else np.nan,
            "median_rows": float(pd.to_numeric(good["n_rows"], errors="coerce").median()) if len(good) else np.nan,
            "median_event_rate": float(pd.to_numeric(good["event_rate"], errors="coerce").median()) if len(good) else np.nan,
        })
    return pd.DataFrame(summaries)


def _correlation_diagnostics(data: pd.DataFrame, formulas: dict[str, str]) -> pd.DataFrame:
    used: set[str] = {"z_task_context_spread"}
    for formula in formulas.values():
        rhs = formula.split("~", 1)[1] if "~" in formula else formula
        for token in rhs.replace("+", " ").replace("*", " ").replace(":", " ").split():
            token = token.strip()
            if token.startswith("z_") and token in data:
                used.add(token)
    rows: list[dict[str, object]] = []
    task = pd.to_numeric(data["z_task_context_spread"], errors="coerce")
    for column in sorted(used):
        numeric = pd.to_numeric(data[column], errors="coerce")
        rows.append({
            "feature": column,
            "correlation_with_task_spread": float(task.corr(numeric)),
            "overall_sd": float(numeric.std(ddof=0)),
            "people_mean": float(numeric[data["set"].eq("people")].mean()),
            "numbers_mean": float(numeric[data["set"].eq("numbers")].mean()),
            "set_mean_difference_numbers_minus_people": float(
                numeric[data["set"].eq("numbers")].mean()
                - numeric[data["set"].eq("people")].mean()
            ),
        })
    return pd.DataFrame(rows)


def _parse_models(value: Sequence[str] | None) -> list[str]:
    return list(value or [
        "primary_task_spread",
        "geometry_adjusted",
        "fully_adjusted_previous_dimensions",
        "fully_adjusted_plus_external_metrics",
    ])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Use all available CPU cores for balanced semantic-item resampling of "
            "the v11.2 task-context-spread mixed models."
        )
    )
    parser.add_argument("--multidimensional-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--repetitions", type=int, default=1000)
    parser.add_argument(
        "--sampling-mode",
        choices=("balanced_subset", "balanced_cluster_bootstrap"),
        default="balanced_subset",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--jobs",
        type=int,
        default=-1,
        help="Number of worker processes. Default -1 uses every visible CPU core.",
    )
    parser.add_argument("--outcome", default="planning_decision_correct")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.multidimensional_dir.expanduser().resolve()
    sample_path = source / "multidimensional_common_sample.csv"
    models_path = source / "multidimensional_glmm_models.csv"
    if not sample_path.exists():
        raise FileNotFoundError(f"Missing {sample_path}")
    if not models_path.exists():
        raise FileNotFoundError(f"Missing {models_path}")

    data = pd.read_csv(sample_path, low_memory=False)
    summaries = pd.read_csv(models_path, low_memory=False)
    required = {
        args.outcome, "set", "item", "item_key", "graph_key", "analysis_condition",
        "z_task_context_spread",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Common sample is missing required columns: {sorted(missing)}")
    data = data.copy()
    data["set"] = data["set"].astype(str)
    data["item"] = data["item"].map(_normalise_item)
    data["item_key"] = data["set"] + "::" + data["item"]

    requested_models = _parse_models(args.models)
    available = summaries[
        summaries["model"].astype(str).isin(requested_models)
        & summaries["status"].astype(str).isin(["ok", "optimisation_warning"])
    ].copy()
    formulas = {
        str(row.model): str(row.formula)
        for row in available.itertuples(index=False)
        if isinstance(row.formula, str) and row.formula.strip()
    }
    unavailable = [name for name in requested_models if name not in formulas]
    if unavailable:
        print(
            "[balanced-item-bootstrap] Skipping unavailable models: "
            + ", ".join(unavailable)
        )
    if not formulas:
        raise ValueError("None of the requested models has a successful saved formula.")

    item_counts = data.groupby("set")["item_key"].nunique().sort_values()
    if len(item_counts) != 2:
        raise ValueError(
            "Balanced two-set resampling requires exactly two semantic sets; found "
            + ", ".join(map(str, item_counts.index))
        )
    small_set = str(item_counts.index[0])
    large_set = str(item_counts.index[1])
    small_items = tuple(sorted(data.loc[data["set"].eq(small_set), "item_key"].unique()))
    large_items = tuple(sorted(data.loc[data["set"].eq(large_set), "item_key"].unique()))
    sample_size = len(small_items)

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "balanced_item_bootstrap_replicates.csv"
    existing = pd.DataFrame()
    successful_pairs: set[tuple[int, str]] = set()
    completed: set[int] = set()
    if args.resume and results_path.exists():
        existing = pd.read_csv(results_path, low_memory=False)
        if not existing.empty:
            good = existing[
                existing["status"].astype(str).isin(["ok", "optimisation_warning"])
                & existing["model"].astype(str).isin(formulas)
            ]
            successful_pairs = {
                (int(row.replicate), str(row.model))
                for row in good.itertuples(index=False)
            }
            completed = {
                replicate
                for replicate in range(int(args.repetitions))
                if all((replicate, model_name) in successful_pairs for model_name in formulas)
            }
            print(
                "[balanced-item-bootstrap] Resuming with "
                f"{len(successful_pairs)} successful model-replicate pairs; "
                f"{len(completed)} complete replicates."
            )

    repetitions = range(int(args.repetitions))
    pending = [
        replicate for replicate in repetitions
        if any((replicate, model_name) not in successful_pairs for model_name in formulas)
    ]
    worker_count = (os.cpu_count() or 1) if args.jobs == -1 else max(1, int(args.jobs))
    worker_count = min(worker_count, max(1, len(pending)))

    print("[balanced-item-bootstrap] Design:")
    print({
        "sampling_mode": args.sampling_mode,
        "small_set": small_set,
        "small_set_items": len(small_items),
        "large_set": large_set,
        "large_set_items": len(large_items),
        "items_per_set_per_replicate": sample_size,
        "models": list(formulas),
        "repetitions": int(args.repetitions),
        "pending_repetitions": len(pending),
        "workers": worker_count,
    })

    new_rows: list[dict[str, object]] = []
    if pending:
        with ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=_init_worker,
            initargs=(
                data, formulas, small_set, large_set, small_items, large_items,
                sample_size, int(args.seed), args.sampling_mode, args.outcome,
                frozenset(successful_pairs),
            ),
        ) as executor:
            futures = {executor.submit(_fit_replicate, replicate): replicate for replicate in pending}
            completed_now = 0
            for future in as_completed(futures):
                replicate = futures[future]
                try:
                    payload = future.result()
                    new_rows.extend(payload["rows"])
                except Exception as exc:
                    for model_name in formulas:
                        new_rows.append({
                            "replicate": replicate,
                            "model": model_name,
                            "status": f"worker_error:{type(exc).__name__}",
                            "error": str(exc),
                        })
                completed_now += 1
                if completed_now % max(1, min(25, len(pending))) == 0:
                    print(
                        f"[balanced-item-bootstrap] Completed {completed_now}/{len(pending)} "
                        "pending replicates."
                    )

    combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True, sort=False)
    if not combined.empty:
        # New attempts replace previous failed rows, while successful rows skipped
        # during --resume remain untouched. This keeps one row per pair.
        combined = combined.drop_duplicates(["replicate", "model"], keep="last")
        combined = combined.sort_values(["replicate", "model"]).reset_index(drop=True)
    combined.to_csv(results_path, index=False)
    failed = combined[
        ~combined["status"].astype(str).isin(["ok", "optimisation_warning"])
    ].copy() if not combined.empty else pd.DataFrame()
    error_columns = [column for column in ["model", "status", "error"] if column in failed]
    if not failed.empty and error_columns:
        error_summary = (
            failed.groupby(error_columns, dropna=False)
            .size().rename("count").reset_index()
            .sort_values("count", ascending=False)
        )
    else:
        error_summary = pd.DataFrame(columns=["model", "status", "error", "count"])
    error_summary.to_csv(output_dir / "balanced_item_bootstrap_error_summary.csv", index=False)
    summary = _summarise(combined, requested_repetitions=int(args.repetitions))
    summary.to_csv(output_dir / "balanced_item_bootstrap_summary.csv", index=False)
    correlations = _correlation_diagnostics(data, formulas)
    correlations.to_csv(output_dir / "balanced_item_feature_correlations.csv", index=False)

    inclusion_rows: list[dict[str, object]] = []
    if not combined.empty and "large_items_drawn" in combined:
        replicate_draws = combined.drop_duplicates("replicate")[["replicate", "large_items_drawn"]]
        counter: dict[str, int] = {item: 0 for item in large_items}
        for drawn in replicate_draws["large_items_drawn"].dropna().astype(str):
            for item in drawn.split("|"):
                if item:
                    counter[item] = counter.get(item, 0) + 1
        inclusion_rows = [{
            "set": large_set,
            "item_key": item,
            "inclusion_count": count,
            "inclusion_fraction": count / max(1, len(replicate_draws)),
        } for item, count in sorted(counter.items())]
    pd.DataFrame(inclusion_rows).to_csv(
        output_dir / "balanced_item_inclusion_frequencies.csv", index=False
    )

    metadata = {
        "source_multidimensional_dir": str(source),
        "models": list(formulas),
        "sampling_mode": args.sampling_mode,
        "small_set": small_set,
        "small_set_items": len(small_items),
        "large_set": large_set,
        "large_set_items": len(large_items),
        "items_per_set_per_replicate": sample_size,
        "repetitions": int(args.repetitions),
        "jobs_requested": int(args.jobs),
        "workers_used": int(worker_count),
        "seed": int(args.seed),
        "outcome": args.outcome,
        "interpretation": (
            "balanced_subset repeatedly includes all items from the smaller set and an equal-sized "
            "without-replacement sample from the larger set. balanced_cluster_bootstrap resamples "
            "equal numbers of item clusters with replacement from both sets."
        ),
    }
    (output_dir / "balanced_item_bootstrap_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("[balanced-item-bootstrap] Summary:")
    print(summary.to_string(index=False))
    if not error_summary.empty:
        print("[balanced-item-bootstrap] Remaining fit errors:")
        print(error_summary.head(20).to_string(index=False))
    print(f"[balanced-item-bootstrap] Results written to {output_dir}")


if __name__ == "__main__":
    main()
