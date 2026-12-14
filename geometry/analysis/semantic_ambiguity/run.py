from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .backends import make_backend
from .datasets import (
    DEFAULT_LABEL_SETS,
    balance_contexts,
    build_prompt_contexts,
    build_synthetic_graph_contexts,
    extract_counterfactual_reasoning_contexts,
    extract_generic_contexts,
    extract_reasoning_contexts,
    load_label_sets,
)
from .metrics import (
    annotate_number_subtypes,
    annotate_semantic_subtypes,
    analyse_shift_spread_performance,
    domain_contrast,
    evaluate_cross_domain_set_transfer,
    evaluate_item_level_transfer,
    evaluate_domain_classification,
    evaluate_number_subtypes,
    evaluate_semantic_subtypes,
    evaluate_set_classification,
    factor_variance,
    leakage_diagnostics,
    matched_relabelling_analysis,
    pairwise_set_tests,
    representative_contexts,
    run_ambiguity_analysis,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyse contextual ambiguity, connectedness, lexical leakage, and domain shift."
    )
    parser.add_argument(
        "--source",
        choices=(
            "prompt", "reasoning", "counterfactual", "reasoning-relabelled",
            "experiment", "synthetic", "graph", "generic", "contrast",
            "counterfactual-contrast", "csv",
        ),
        default="prompt",
        help=(
            "prompt=actual label-bearing graph text; reasoning=observed saved reasoning; "
            "counterfactual/reasoning-relabelled=relabel current runs without new model calls; "
            "experiment=prompt+observed reasoning; synthetic=matched control; "
            "contrast=experiment+generic; counterfactual-contrast=relabelled reasoning+generic."
        ),
    )
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument(
        "--contexts-cache",
        type=Path,
        help="Reusable raw context CSV. Existing matching caches are loaded; missing caches are created.",
    )
    parser.add_argument("--refresh-contexts", action="store_true")
    parser.add_argument("--generic-corpus", type=Path)
    parser.add_argument("--generic-text-column")
    parser.add_argument("--label-sets", type=Path, default=DEFAULT_LABEL_SETS)
    parser.add_argument(
        "--sets",
        default="people,places,numbers",
        help="Comma-separated target sets from label_sets.json.",
    )
    parser.add_argument(
        "--counterfactual-base-sets",
        default="people,numbers",
        help="Observed saved-run sets used as counterfactual sentence bases.",
    )
    parser.add_argument(
        "--counterfactual-mode",
        choices=("focal-only", "all-labels"),
        default="focal-only",
        help="focal-only exposes one target label and masks all other graph nodes.",
    )
    parser.add_argument(
        "--common-items-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Restrict relabelled sets to their shared canonical item range (12 when months is included).",
    )
    parser.add_argument(
        "--context-candidate-cap",
        type=int,
        default=500,
        help="Reservoir cap per observed base-set/canonical-item before semantic expansion.",
    )
    parser.add_argument("--maps-root", type=Path)
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--max-maps", type=int)
    parser.add_argument("--max-result-files", type=int)
    parser.add_argument("--numeric-policy", choices=("strict", "loose"), default="strict")
    parser.add_argument(
        "--min-context-tokens",
        type=int,
        default=5,
        help="Drop very short reasoning fragments before relabelling/embedding.",
    )
    parser.add_argument(
        "--reasoning-style",
        choices=("prose", "path", "all"),
        default="prose",
        help="Use semantic prose by default; analyse route/path notation separately with path or all.",
    )

    parser.add_argument(
        "--backend",
        choices=("tfidf", "hf-transformer", "sentence-transformer"),
        default="tfidf",
    )
    parser.add_argument("--model", default="BAAI/bge-large-en-v1.5")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pooling", choices=("auto", "cls", "mean"), default="auto")
    parser.add_argument("--dimension", type=int, default=256)
    parser.add_argument("--cache-dir", help="Hugging Face model cache directory.")
    parser.add_argument(
        "--embedding-cache-dir",
        type=Path,
        help="Optional reusable .npy embedding cache keyed by texts and backend settings.",
    )
    parser.add_argument("--local-files-only", action="store_true")

    parser.add_argument("--max-contexts-per-item", type=int, default=100)
    parser.add_argument("--generic-max-contexts-per-item", type=int, default=200)
    parser.add_argument(
        "--contrast-common-items-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "For contrast sources, retain only set/item pairs present in both the experiment "
            "and generic domains. This avoids comparing different item pools."
        ),
    )
    parser.add_argument("--min-contexts-per-item", type=int, default=2)
    parser.add_argument("--clusters", type=int, default=10)
    parser.add_argument("--neighbours", type=int, default=10)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--domain-permutations", type=int, default=200)
    parser.add_argument(
        "--cross-domain-transfer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run direct generic↔task semantic-set transfer with per-set recall.",
    )
    parser.add_argument(
        "--shift-spread-performance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Run the item-level test linking task–generic shift and generic spread "
            "to held-out generic→task prediction performance."
        ),
    )
    parser.add_argument(
        "--shift-spread-permutations",
        type=int,
        default=1000,
        help="Permutation count for the item-level shift–spread performance test.",
    )
    parser.add_argument(
        "--subtype-analysis",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run transparent weak-label contextual-role analysis within every requested semantic set.",
    )
    parser.add_argument(
        "--subtype-sets",
        default="people,places,numbers,colors,objects,months",
        help="Comma-separated semantic sets included in within-class subtype prediction.",
    )
    parser.add_argument(
        "--subtype-min-class-contexts",
        type=int,
        default=10,
        help="Minimum contexts required to retain a weak subtype for classification.",
    )
    parser.add_argument(
        "--number-subtype-analysis",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Deprecated compatibility switch. Use --subtype-analysis and --subtype-sets.",
    )
    parser.add_argument(
        "--number-subtype-min-class-contexts",
        type=int,
        default=None,
        help="Deprecated compatibility alias for --subtype-min-class-contexts.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--representations",
        default="sentence,masked_target,masked_all",
        help="Comma-separated text columns.",
    )
    parser.add_argument("--representative-items", type=int, default=5)
    parser.add_argument("--save-contexts", action="store_true")
    parser.add_argument(
        "--prepare-contexts-only",
        action="store_true",
        help="Extract, validate, cache, and inventory contexts, then exit before embedding.",
    )
    parser.add_argument("--save-embeddings", action="store_true")
    parser.add_argument("--min-free-mb", type=int, default=256)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis/semantic_ambiguity/results/latest"),
    )
    return parser.parse_args()


def _preflight(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    free_mb = shutil.disk_usage(args.output_dir).free / (1024 * 1024)
    if free_mb < args.min_free_mb:
        raise OSError(
            f"Only {free_mb:.0f} MB free at {args.output_dir}; refusing to start because "
            f"--min-free-mb={args.min_free_mb}. Clear the failed package cache/virtualenv or "
            "write to another volume."
        )
    if args.source in {"generic", "contrast", "counterfactual-contrast"} and args.generic_corpus is None:
        raise ValueError(f"--generic-corpus is required for --source {args.source}.")
    if args.source == "csv" and args.input_csv is None:
        raise ValueError("--input-csv is required for --source csv.")


def _csv_values(value: str) -> list[str]:
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _context_signature(args: argparse.Namespace, selected_sets: list[str]) -> dict[str, object]:
    return {
        "schema": 4,
        "source": args.source,
        "sets": selected_sets,
        "label_sets": str(args.label_sets.resolve()),
        "maps_root": str(args.maps_root.resolve()) if args.maps_root else None,
        "results_root": str(args.results_root.resolve()) if args.results_root else None,
        "generic_corpus": str(args.generic_corpus.resolve()) if args.generic_corpus else None,
        "generic_text_column": args.generic_text_column,
        "generic_max_contexts_per_item": args.generic_max_contexts_per_item,
        "contrast_common_items_only": args.contrast_common_items_only,
        "max_maps": args.max_maps,
        "max_result_files": args.max_result_files,
        "numeric_policy": args.numeric_policy,
        "min_context_tokens": args.min_context_tokens,
        "reasoning_style": args.reasoning_style,
        "counterfactual_base_sets": _csv_values(args.counterfactual_base_sets),
        "counterfactual_mode": args.counterfactual_mode,
        "common_items_only": args.common_items_only,
        "context_candidate_cap": args.context_candidate_cap,
    }


def _cache_metadata_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".meta.json")


def _extract_raw_frame(
    args: argparse.Namespace,
    labels: dict[str, list[str]],
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    if args.source in {"prompt", "experiment", "contrast"}:
        frames.append(build_prompt_contexts(args.maps_root, labels, args.max_maps))
    if args.source in {"reasoning", "experiment", "contrast"}:
        observed = extract_reasoning_contexts(
            args.results_root,
            args.maps_root,
            numeric_policy=args.numeric_policy,
            max_files=args.max_result_files,
            min_context_tokens=args.min_context_tokens,
            reasoning_style=args.reasoning_style,
        )
        if not observed.empty:
            observed = observed[observed["set"].isin(labels)].copy()
        frames.append(observed)
    if args.source in {"counterfactual", "reasoning-relabelled", "counterfactual-contrast"}:
        frames.append(
            extract_counterfactual_reasoning_contexts(
                args.results_root,
                args.maps_root,
                label_sets=labels,
                base_sets=_csv_values(args.counterfactual_base_sets),
                numeric_policy=args.numeric_policy,
                mode=args.counterfactual_mode,
                common_items_only=args.common_items_only,
                max_files=args.max_result_files,
                min_context_tokens=args.min_context_tokens,
                reasoning_style=args.reasoning_style,
                candidate_cap_per_base_item=args.context_candidate_cap,
                seed=args.seed,
            )
        )
    if args.source in {"synthetic", "graph"}:
        frames.append(build_synthetic_graph_contexts(args.maps_root, labels, args.max_maps))
    if args.source in {"generic", "contrast", "counterfactual-contrast"}:
        frames.append(
            extract_generic_contexts(
                args.generic_corpus,
                labels,
                text_column=args.generic_text_column,
                max_contexts_per_item=args.generic_max_contexts_per_item,
            )
        )
    if args.source == "csv":
        frames.append(pd.read_csv(args.input_csv, low_memory=False))
    frames = [frame for frame in frames if frame is not None and not frame.empty]
    if not frames:
        raise ValueError("No contexts were extracted from the selected source.")
    return pd.concat(frames, ignore_index=True, sort=False)


def _generic_coverage(
    frame: pd.DataFrame,
    labels: dict[str, list[str]],
    minimum_contexts: int,
) -> pd.DataFrame:
    generic = frame[frame.get("domain", pd.Series("", index=frame.index)).astype(str) == "generic"].copy()
    rows: list[dict[str, object]] = []
    for set_name, set_labels in labels.items():
        subset = generic[generic["set"].astype(str) == set_name]
        available = subset.groupby("item").size() if not subset.empty else pd.Series(dtype=int)
        eligible = available[available >= 1]
        rows.append({
            "set": set_name,
            "requested_items": len(set_labels),
            "matched_items_any": int(len(eligible)),
            "matched_items_minimum": int((available >= minimum_contexts).sum()),
            "contexts": int(len(subset)),
            "median_contexts_per_matched_item": (
                float(eligible.median()) if len(eligible) else 0.0
            ),
        })
    return pd.DataFrame(rows)


def _restrict_contrast_to_common_items(
    frame: pd.DataFrame,
    experiment_domains: set[str],
    minimum_contexts: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    generic_counts = (
        frame.loc[frame["domain"].astype(str) == "generic"]
        .groupby(["set", "item"])
        .size()
    )
    experiment_counts = (
        frame.loc[frame["domain"].astype(str).isin(experiment_domains)]
        .groupby(["set", "item"])
        .size()
    )
    generic_pairs = {tuple(map(str, pair)) for pair, count in generic_counts.items() if count >= minimum_contexts}
    experiment_pairs = {tuple(map(str, pair)) for pair, count in experiment_counts.items() if count >= minimum_contexts}
    common = generic_pairs & experiment_pairs
    coverage_rows = []
    for set_name in sorted(frame["set"].astype(str).unique()):
        gen = {pair for pair in generic_pairs if pair[0] == set_name}
        exp = {pair for pair in experiment_pairs if pair[0] == set_name}
        both = gen & exp
        coverage_rows.append({
            "set": set_name,
            "experiment_items": len(exp),
            "generic_items": len(gen),
            "common_items": len(both),
        })
    coverage = pd.DataFrame(coverage_rows)
    if not common:
        return frame.iloc[0:0].copy(), coverage
    pairs = pd.MultiIndex.from_frame(frame[["set", "item"]].astype(str))
    common_index = pd.MultiIndex.from_tuples(sorted(common), names=["set", "item"])
    return frame[pairs.isin(common_index)].copy(), coverage


def _load_frame(args: argparse.Namespace) -> pd.DataFrame:
    selected_sets = _csv_values(args.sets)
    labels = load_label_sets(args.label_sets, selected_sets=selected_sets)
    signature = _context_signature(args, selected_sets)

    raw: pd.DataFrame
    if args.contexts_cache and args.contexts_cache.exists() and not args.refresh_contexts:
        metadata_path = _cache_metadata_path(args.contexts_cache)
        if metadata_path.exists():
            cached_signature = json.loads(metadata_path.read_text(encoding="utf-8"))
            if cached_signature != signature:
                raise ValueError(
                    f"Context cache {args.contexts_cache} was created with different extraction "
                    "settings. Pass --refresh-contexts or choose another cache path."
                )
        else:
            print(f"[warning] Loading context cache without metadata: {args.contexts_cache}")
        print(f"[semantic-ambiguity] Reusing contexts from {args.contexts_cache}")
        raw = pd.read_csv(args.contexts_cache, low_memory=False)
    else:
        raw = _extract_raw_frame(args, labels)
        if args.contexts_cache:
            args.contexts_cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.contexts_cache.with_suffix(args.contexts_cache.suffix + ".tmp")
            raw.to_csv(temporary, index=False)
            temporary.replace(args.contexts_cache)
            _cache_metadata_path(args.contexts_cache).write_text(
                json.dumps(signature, indent=2), encoding="utf-8"
            )
            print(f"[semantic-ambiguity] Cached raw contexts at {args.contexts_cache}")

    for required in ("set", "item", "sentence"):
        if required not in raw:
            raise ValueError(f"Missing required context column: {required}")

    if args.source in {"generic", "contrast", "counterfactual-contrast"}:
        coverage = _generic_coverage(raw, labels, args.min_contexts_per_item)
        coverage_path = args.output_dir / "generic_coverage_raw.csv"
        coverage.to_csv(coverage_path, index=False)
        generic_rows = raw[raw.get("domain", pd.Series("", index=raw.index)).astype(str) == "generic"]
        if generic_rows.empty:
            raise ValueError(
                "The generic corpus produced zero contexts. Verify that --generic-corpus exists, "
                "that --generic-text-column is correct, and that the corpus contains the requested "
                f"labels. Raw coverage was written to {coverage_path}."
            )
        print("[semantic-ambiguity] Raw generic coverage:")
        print(coverage.to_string(index=False))

    if args.source == "contrast":
        experiment_sets = set(
            raw.loc[raw.get("domain", pd.Series("", index=raw.index)).astype(str) == "experiment", "set"]
            .astype(str)
            .unique()
        )
        missing = sorted(set(labels) - experiment_sets)
        if missing:
            print(
                "[warning] --source contrast uses observed prompt/reasoning runs. "
                f"No experiment-side rows exist for: {', '.join(missing)}. "
                "Use --source counterfactual-contrast to compare all requested semantic sets "
                "while reusing current runs."
            )

    if args.source in {"contrast", "counterfactual-contrast"} and args.contrast_common_items_only:
        experiment_domains = (
            {"counterfactual_experiment"}
            if args.source == "counterfactual-contrast"
            else {"experiment"}
        )
        raw, common_coverage = _restrict_contrast_to_common_items(
            raw, experiment_domains, args.min_contexts_per_item
        )
        common_coverage.to_csv(args.output_dir / "contrast_item_coverage.csv", index=False)
        if raw.empty:
            raise ValueError(
                "No set/item pairs occur in both the experiment and generic domains. "
                "Inspect generic_coverage_raw.csv and contrast_item_coverage.csv, or pass "
                "--no-contrast-common-items-only for an unpaired descriptive run."
            )
        print("[semantic-ambiguity] Contrast common-item coverage:")
        print(common_coverage.to_string(index=False))
    if "domain" not in raw:
        raw["domain"] = "unknown"
    if "canonical_item" not in raw:
        raw["canonical_item"] = raw["item"]
    for optional in ("masked_target", "masked_all"):
        if optional not in raw:
            raw[optional] = raw["sentence"]
    for optional in (
        "source", "role", "trial_id", "result_file", "graph_naming", "match_id",
        "context_id", "base_set", "counterfactual_mode", "reasoning_style",
    ):
        if optional not in raw:
            raw[optional] = ""
    return balance_contexts(
        raw,
        max_contexts_per_item=args.max_contexts_per_item,
        min_contexts_per_item=args.min_contexts_per_item,
        seed=args.seed,
        by_domain=True,
    )


def _embedding_cache_key(
    args: argparse.Namespace,
    representation: str,
    texts: list[str],
) -> str:
    digest = hashlib.sha256()
    settings = {
        "backend": args.backend,
        "model": args.model if args.backend != "tfidf" else None,
        "pooling": args.pooling,
        "dimension": args.dimension,
        "representation": representation,
    }
    digest.update(json.dumps(settings, sort_keys=True).encode("utf-8"))
    for text in texts:
        digest.update(b"\x00")
        digest.update(text.encode("utf-8", errors="ignore"))
    return digest.hexdigest()[:20]


def _embed_with_cache(
    args: argparse.Namespace,
    backend,
    representation: str,
    texts: list[str],
) -> np.ndarray:
    if args.embedding_cache_dir is None:
        return backend.embed(texts)
    args.embedding_cache_dir.mkdir(parents=True, exist_ok=True)
    key = _embedding_cache_key(args, representation, texts)
    path = args.embedding_cache_dir / f"{representation}_{key}.npy"
    if path.exists():
        print(f"[semantic-ambiguity] Reusing embeddings from {path}")
        return np.load(path, mmap_mode=None)
    embeddings = backend.embed(texts)
    temporary = path.with_suffix(".tmp.npy")
    np.save(temporary, embeddings)
    temporary.replace(path)
    print(f"[semantic-ambiguity] Cached embeddings at {path}")
    return embeddings

def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    if frame is None or frame.empty:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _context_quality(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    data["token_count"] = data["sentence"].fillna("").astype(str).str.findall(
        r"[A-Za-z]+|\d+"
    ).str.len()
    grouping = [column for column in ("source", "base_set", "set", "reasoning_style") if column in data]
    if not grouping:
        grouping = ["set"]
    return (
        data.groupby(grouping, dropna=False, as_index=False)
        .agg(
            contexts=("sentence", "size"),
            unique_surface_contexts=("sentence", "nunique"),
            unique_base_contexts=("context_id", "nunique"),
            median_tokens=("token_count", "median"),
            p10_tokens=("token_count", lambda values: values.quantile(0.10)),
            p90_tokens=("token_count", lambda values: values.quantile(0.90)),
        )
        .assign(
            duplicate_surface_fraction=lambda table: 1.0
            - table["unique_surface_contexts"] / table["contexts"]
        )
    )


def main() -> None:
    args = parse_args()
    _preflight(args)
    frame = _load_frame(args).reset_index(drop=True)
    if frame.empty:
        raise ValueError("Balancing removed all contexts; lower --min-contexts-per-item.")

    inventory = (
        frame.groupby(["domain", "source", "set"], as_index=False)
        .agg(contexts=("sentence", "size"), items=("item", "nunique"), trials=("trial_id", "nunique"))
    )
    _write_csv(inventory, args.output_dir / "context_inventory.csv")
    _write_csv(_context_quality(frame), args.output_dir / "context_quality.csv")
    if "base_set" in frame and frame["base_set"].fillna("").astype(str).str.len().gt(0).any():
        base_inventory = (
            frame.groupby(["source", "base_set", "set"], as_index=False)
            .agg(
                contexts=("sentence", "size"),
                base_contexts=("context_id", "nunique"),
                items=("item", "nunique"),
            )
        )
        _write_csv(base_inventory, args.output_dir / "base_context_inventory.csv")
    if args.save_contexts:
        _write_csv(frame, args.output_dir / "contexts.csv")

    if args.source in {"synthetic", "graph"}:
        print("[warning] --source graph/synthetic is a matched control and was not shown to the models; use --source prompt for experiment context.")
    print("[semantic-ambiguity] Context inventory:")
    print(inventory.to_string(index=False))

    available_domains = set(frame["domain"].astype(str).unique())
    analysis_experiment_domain = (
        "counterfactual_experiment"
        if "counterfactual_experiment" in available_domains
        else "experiment"
    )

    if args.prepare_contexts_only:
        metadata = {
            "source": args.source,
            "stage": "contexts_only",
            "seed": args.seed,
            "n_contexts": len(frame),
            "n_items": int(frame.groupby(["domain", "set", "item"]).ngroups),
            "sets": sorted(frame["set"].astype(str).unique()),
            "requested_sets": _csv_values(args.sets),
            "counterfactual_base_sets": _csv_values(args.counterfactual_base_sets),
            "counterfactual_mode": args.counterfactual_mode,
            "common_items_only": args.common_items_only,
            "contrast_common_items_only": args.contrast_common_items_only,
            "context_candidate_cap": args.context_candidate_cap,
            "min_context_tokens": args.min_context_tokens,
            "reasoning_style": args.reasoning_style,
            "contexts_cache": str(args.contexts_cache) if args.contexts_cache else None,
        }
        (args.output_dir / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        print("[semantic-ambiguity] Context preparation complete; embedding was skipped.")
        return

    representations = [value.strip() for value in args.representations.split(",") if value.strip()]
    missing = [value for value in representations if value not in frame]
    if missing:
        raise ValueError(f"Unknown representations: {missing}")

    backend = make_backend(
        args.backend,
        model_name=args.model,
        device=args.device,
        batch_size=args.batch_size,
        dimension=args.dimension,
        seed=args.seed,
        pooling=args.pooling,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )

    classifications: list[pd.DataFrame] = []
    domain_classifications: list[pd.DataFrame] = []
    cross_domain_overall_frames: list[pd.DataFrame] = []
    subtype_classification_frames: list[pd.DataFrame] = []
    item_transfer_frames: list[pd.DataFrame] = []
    shift_spread_coefficient_frames: list[pd.DataFrame] = []
    shift_spread_model_frames: list[pd.DataFrame] = []
    shift_spread_correlation_frames: list[pd.DataFrame] = []
    shift_spread_set_summary_frames: list[pd.DataFrame] = []
    sentence_contrast_summary: pd.DataFrame | None = None
    sentence_transfer_per_set: pd.DataFrame | None = None
    representative_candidates: tuple[pd.DataFrame, np.ndarray, pd.DataFrame] | None = None

    subtype_sets = _csv_values(args.subtype_sets)
    subtype_min_contexts = (
        args.number_subtype_min_class_contexts
        if args.number_subtype_min_class_contexts is not None
        else args.subtype_min_class_contexts
    )
    subtype_enabled = args.subtype_analysis
    if args.number_subtype_analysis is False:
        subtype_sets = [name for name in subtype_sets if name != "numbers"]
    elif args.number_subtype_analysis is True and "numbers" not in subtype_sets:
        subtype_sets.append("numbers")

    subtype_annotations = pd.DataFrame()
    if subtype_enabled:
        subtype_annotations = annotate_semantic_subtypes(
            frame, semantic_sets=subtype_sets, generic_domain="generic"
        )
        if not subtype_annotations.empty:
            _write_csv(subtype_annotations, args.output_dir / "semantic_subtype_annotations.csv")
            examples = (
                subtype_annotations.sort_values(["semantic_set", "semantic_subtype", "item", "context_id"])
                .groupby(["semantic_set", "semantic_subtype"], group_keys=False)
                .head(5)
                .reset_index(drop=True)
            )
            _write_csv(examples, args.output_dir / "semantic_subtype_examples.csv")

            # Preserve the v5 numerical-only files for existing analysis scripts.
            number_annotations = subtype_annotations[subtype_annotations["semantic_set"].eq("numbers")].copy()
            if not number_annotations.empty:
                number_annotations = number_annotations.rename(columns={"semantic_subtype": "number_subtype"})
                _write_csv(number_annotations, args.output_dir / "number_subtype_annotations.csv")
                number_examples = (
                    number_annotations.sort_values(["number_subtype", "item", "context_id"])
                    .groupby("number_subtype", group_keys=False)
                    .head(5)
                    .reset_index(drop=True)
                )
                _write_csv(number_examples, args.output_dir / "number_subtype_examples.csv")

    for representation in representations:
        print(f"[semantic-ambiguity] Embedding {len(frame):,} {representation!r} contexts...")
        texts = frame[representation].fillna("").astype(str).tolist()
        embeddings = _embed_with_cache(args, backend, representation, texts)
        if args.save_embeddings:
            np.save(args.output_dir / f"embeddings_{representation}.npy", embeddings)

        item_metrics, set_summary, _ = run_ambiguity_analysis(
            frame, embeddings, args.clusters, args.neighbours, args.seed
        )
        _write_csv(item_metrics, args.output_dir / f"item_metrics_{representation}.csv")
        _write_csv(set_summary, args.output_dir / f"set_summary_{representation}.csv")
        _write_csv(
            pairwise_set_tests(item_metrics, permutations=args.permutations, seed=args.seed),
            args.output_dir / f"paired_set_tests_{representation}.csv",
        )
        _write_csv(
            factor_variance(frame, embeddings),
            args.output_dir / f"factor_variance_{representation}.csv",
        )

        matched_detail, matched_summary = matched_relabelling_analysis(frame, embeddings)
        _write_csv(matched_detail, args.output_dir / f"matched_relabelling_{representation}.csv")
        _write_csv(matched_summary, args.output_dir / f"matched_relabelling_summary_{representation}.csv")

        contrast_detail, contrast_summary = domain_contrast(
            frame,
            embeddings,
            experiment_domain=analysis_experiment_domain,
            k_neighbours=args.neighbours,
            permutations=args.domain_permutations,
            seed=args.seed,
        )
        _write_csv(contrast_detail, args.output_dir / f"domain_shift_items_{representation}.csv")
        _write_csv(contrast_summary, args.output_dir / f"domain_shift_summary_{representation}.csv")
        if representation == "sentence" and not contrast_summary.empty:
            sentence_contrast_summary = contrast_summary.copy()

        if args.cross_domain_transfer:
            transfer_overall, transfer_per_set, transfer_confusion = evaluate_cross_domain_set_transfer(
                frame,
                embeddings,
                experiment_domain=analysis_experiment_domain,
                generic_domain="generic",
                n_splits=args.folds,
                seed=args.seed,
            )
            if not transfer_overall.empty:
                transfer_overall.insert(0, "representation", representation)
                transfer_per_set.insert(0, "representation", representation)
                transfer_confusion.insert(0, "representation", representation)
                _write_csv(
                    transfer_overall,
                    args.output_dir / f"cross_domain_transfer_overall_{representation}.csv",
                )
                _write_csv(
                    transfer_per_set,
                    args.output_dir / f"cross_domain_transfer_per_set_{representation}.csv",
                )
                _write_csv(
                    transfer_confusion,
                    args.output_dir / f"cross_domain_transfer_confusion_{representation}.csv",
                )
                cross_domain_overall_frames.append(transfer_overall)
                if representation == "sentence":
                    sentence_transfer_per_set = transfer_per_set.copy()

        if args.shift_spread_performance and not contrast_detail.empty:
            item_transfer = evaluate_item_level_transfer(
                frame,
                embeddings,
                contrast_detail=contrast_detail,
                experiment_domain=analysis_experiment_domain,
                generic_domain="generic",
                n_splits=args.folds,
                seed=args.seed,
            )
            if not item_transfer.empty:
                coefficients, models, correlations, set_performance = analyse_shift_spread_performance(
                    item_transfer,
                    fixed_effect_columns=("set",),
                    permutations=args.shift_spread_permutations,
                    seed=args.seed,
                )
                for output in (item_transfer, coefficients, models, correlations, set_performance):
                    if not output.empty:
                        output.insert(0, "representation", representation)
                _write_csv(
                    item_transfer,
                    args.output_dir / f"item_shift_spread_transfer_{representation}.csv",
                )
                _write_csv(
                    coefficients,
                    args.output_dir / f"shift_spread_performance_regression_{representation}.csv",
                )
                _write_csv(
                    models,
                    args.output_dir / f"shift_spread_performance_models_{representation}.csv",
                )
                _write_csv(
                    correlations,
                    args.output_dir / f"shift_spread_performance_correlations_{representation}.csv",
                )
                _write_csv(
                    set_performance,
                    args.output_dir / f"shift_spread_performance_set_summary_{representation}.csv",
                )
                item_transfer_frames.append(item_transfer)
                if not coefficients.empty:
                    shift_spread_coefficient_frames.append(coefficients)
                if not models.empty:
                    shift_spread_model_frames.append(models)
                if not correlations.empty:
                    shift_spread_correlation_frames.append(correlations)
                if not set_performance.empty:
                    shift_spread_set_summary_frames.append(set_performance)

        if subtype_enabled and not subtype_annotations.empty:
            subtype_summary, subtype_classification, subtype_per_class = evaluate_semantic_subtypes(
                subtype_annotations,
                embeddings,
                n_splits=args.folds,
                seed=args.seed,
                min_class_contexts=subtype_min_contexts,
            )
            _write_csv(
                subtype_summary,
                args.output_dir / f"semantic_subtype_summary_{representation}.csv",
            )
            if not subtype_classification.empty:
                subtype_classification.insert(0, "representation", representation)
                subtype_classification_frames.append(subtype_classification.copy())
            _write_csv(
                subtype_classification,
                args.output_dir / f"semantic_subtype_classification_{representation}.csv",
            )
            _write_csv(
                subtype_per_class,
                args.output_dir / f"semantic_subtype_per_class_{representation}.csv",
            )

            # Preserve v5 numerical-only outputs.
            number_annotations = subtype_annotations[subtype_annotations["semantic_set"].eq("numbers")].copy()
            if not number_annotations.empty:
                number_annotations = number_annotations.rename(columns={"semantic_subtype": "number_subtype"})
                number_summary, number_classification, number_per_class = evaluate_number_subtypes(
                    number_annotations,
                    embeddings,
                    n_splits=args.folds,
                    seed=args.seed,
                    min_class_contexts=subtype_min_contexts,
                )
                _write_csv(number_summary, args.output_dir / f"number_subtype_summary_{representation}.csv")
                _write_csv(number_classification, args.output_dir / f"number_subtype_classification_{representation}.csv")
                _write_csv(number_per_class, args.output_dir / f"number_subtype_per_class_{representation}.csv")

        classification = evaluate_set_classification(frame, embeddings, args.folds, args.seed)
        if not classification.empty:
            classification.insert(0, "representation", representation)
            classifications.append(classification)
        domain_classification = evaluate_domain_classification(frame, embeddings, args.folds, args.seed)
        if not domain_classification.empty:
            domain_classification.insert(0, "representation", representation)
            domain_classifications.append(domain_classification)

        if representative_candidates is None:
            representative_candidates = (frame, embeddings, item_metrics)
        print(set_summary.to_string(index=False), "\n")

    if subtype_classification_frames:
        subtype_all = pd.concat(subtype_classification_frames, ignore_index=True)
        _write_csv(subtype_all, args.output_dir / "semantic_subtype_classification.csv")
        means = subtype_all[subtype_all["fold"].astype(str).eq("mean")].copy()
        if not means.empty:
            columns = [
                "representation", "semantic_set", "protocol", "n_classes",
                "chance_level", "balanced_accuracy", "macro_f1",
            ]
            _write_csv(
                means[[column for column in columns if column in means]],
                args.output_dir / "semantic_subtype_predictability_summary.csv",
            )

    if item_transfer_frames:
        _write_csv(
            pd.concat(item_transfer_frames, ignore_index=True),
            args.output_dir / "item_shift_spread_transfer.csv",
        )
    if shift_spread_coefficient_frames:
        coefficient_all = pd.concat(shift_spread_coefficient_frames, ignore_index=True)
        _write_csv(coefficient_all, args.output_dir / "shift_spread_performance_regression.csv")
    if shift_spread_model_frames:
        model_all = pd.concat(shift_spread_model_frames, ignore_index=True)
        _write_csv(model_all, args.output_dir / "shift_spread_performance_models.csv")
        primary_models = model_all[
            model_all["representation"].eq("sentence")
            & model_all["outcome"].eq("mean_true_class_probability")
            & model_all["model"].isin([
                "shift_spread_interaction_set_fixed_effects",
                "relative_shift_set_fixed_effects",
            ])
        ]
        if not primary_models.empty:
            print("[semantic-ambiguity] Shift–spread→performance primary models:")
            print(
                primary_models[[
                    "model", "n_items", "r_squared", "delta_r_squared",
                    "geometry_permutation_p", "covariance_type",
                ]].to_string(index=False)
            )
    if shift_spread_correlation_frames:
        _write_csv(
            pd.concat(shift_spread_correlation_frames, ignore_index=True),
            args.output_dir / "shift_spread_performance_correlations.csv",
        )
    if shift_spread_set_summary_frames:
        _write_csv(
            pd.concat(shift_spread_set_summary_frames, ignore_index=True),
            args.output_dir / "shift_spread_performance_set_summary.csv",
        )

    if classifications:
        classification_frame = pd.concat(classifications, ignore_index=True)
        _write_csv(classification_frame, args.output_dir / "set_classification.csv")
        _write_csv(leakage_diagnostics(classification_frame), args.output_dir / "lexical_leakage.csv")
        print("[semantic-ambiguity] Set classification means:")
        print(
            classification_frame[classification_frame["fold"] == "mean"]
            [["representation", "protocol", "n_classes", "chance_level", "balanced_accuracy", "macro_f1"]]
            .to_string(index=False)
        )
    if domain_classifications:
        _write_csv(pd.concat(domain_classifications, ignore_index=True), args.output_dir / "domain_classification.csv")
    if cross_domain_overall_frames:
        transfer_all = pd.concat(cross_domain_overall_frames, ignore_index=True)
        _write_csv(transfer_all, args.output_dir / "cross_domain_transfer_overall.csv")
        print("[semantic-ambiguity] Cross-domain set-transfer means:")
        printable = transfer_all[transfer_all["fold"].isin(["all", "mean"])][
            ["representation", "direction", "protocol", "fold", "balanced_accuracy", "macro_f1"]
        ]
        print(printable.to_string(index=False))

    if sentence_contrast_summary is not None and sentence_transfer_per_set is not None:
        transfer = sentence_transfer_per_set[
            sentence_transfer_per_set["direction"].eq("generic_to_experiment")
            & (
                (sentence_transfer_per_set["protocol"].eq("same_items") & sentence_transfer_per_set["fold"].eq("all"))
                | (sentence_transfer_per_set["protocol"].eq("unseen_items") & sentence_transfer_per_set["fold"].eq("mean"))
            )
        ][["set", "protocol", "recall"]].copy()
        if not transfer.empty:
            transfer = transfer.pivot(index="set", columns="protocol", values="recall").reset_index()
            transfer = transfer.rename(columns={
                "same_items": "generic_to_task_recall_same_items",
                "unseen_items": "generic_to_task_recall_unseen_items",
            })
            merged = sentence_contrast_summary.merge(transfer, on="set", how="left")
            merged["generic_minus_task_spread"] = merged["generic_spread"] - merged["experiment_spread"]
            merged["generic_to_task_spread_ratio"] = merged["generic_spread"] / merged["experiment_spread"].replace(0, np.nan)
            _write_csv(merged, args.output_dir / "shift_spread_transfer_summary.csv")

    if representative_candidates is not None:
        rep_frame, rep_embeddings, rep_metrics = representative_candidates
        _write_csv(
            representative_contexts(
                rep_frame, rep_embeddings, rep_metrics, items_per_set=args.representative_items
            ),
            args.output_dir / "representative_sentences.csv",
        )

    metadata = {
        "source": args.source,
        "backend": args.backend,
        "model": args.model if args.backend != "tfidf" else None,
        "device": args.device,
        "seed": args.seed,
        "n_contexts": len(frame),
        "n_items": int(frame.groupby(["domain", "set", "item"]).ngroups),
        "domains": sorted(frame["domain"].astype(str).unique()),
        "sets": sorted(frame["set"].astype(str).unique()),
        "requested_sets": _csv_values(args.sets),
        "counterfactual_base_sets": _csv_values(args.counterfactual_base_sets),
        "counterfactual_mode": args.counterfactual_mode,
        "common_items_only": args.common_items_only,
        "contrast_common_items_only": args.contrast_common_items_only,
        "context_candidate_cap": args.context_candidate_cap,
        "min_context_tokens": args.min_context_tokens,
        "reasoning_style": args.reasoning_style,
        "contexts_cache": str(args.contexts_cache) if args.contexts_cache else None,
        "embedding_cache_dir": str(args.embedding_cache_dir) if args.embedding_cache_dir else None,
        "representations": representations,
        "contexts_saved": args.save_contexts,
        "embeddings_saved": args.save_embeddings,
        "clusters_requested": args.clusters,
        "neighbours": args.neighbours,
        "cross_domain_transfer": args.cross_domain_transfer,
        "shift_spread_performance": args.shift_spread_performance,
        "shift_spread_permutations": args.shift_spread_permutations,
        "subtype_analysis": subtype_enabled,
        "subtype_sets": subtype_sets,
        "subtype_min_class_contexts": subtype_min_contexts,
        "number_subtype_analysis_compat": args.number_subtype_analysis,
        "note": "synthetic is a control; prompt/reasoning are experiment-derived contexts",
    }
    (args.output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[semantic-ambiguity] Results written to {args.output_dir}")


if __name__ == "__main__":
    main()
