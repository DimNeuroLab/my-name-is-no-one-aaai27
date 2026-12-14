#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
MODE="${1:-verify}"

case "$MODE" in
  verify)
    # Fast, network-free verification deliberately avoids environment installation.
    # Override with PYTHON_BIN=/path/to/python when needed.
    PYTHON_BIN="${PYTHON_BIN:-python3}"
    export PYTHONDONTWRITEBYTECODE=1
    cd "$ROOT"
    "$PYTHON_BIN" tools/verify_code_manifest.py
    TMP_RESULTS="$(mktemp -d "${TMPDIR:-/tmp}/aaai27-verify.XXXXXX")"
    trap 'rm -rf "$TMP_RESULTS"' EXIT
    "$PYTHON_BIN" tools/build_core_tables.py \
      --results-root core_benchmark/results --output-dir "$TMP_RESULTS"
    "$PYTHON_BIN" tools/build_supplement_tables.py --output-dir "$TMP_RESULTS"
    "$PYTHON_BIN" tools/verify_rebuilt_tables.py \
      --generated-dir "$TMP_RESULTS" --reference-dir results
    "$PYTHON_BIN" verify_headline_results.py
    "$PYTHON_BIN" tools/verify_countermodel_archive.py
    "$PYTHON_BIN" tools/audit_generation_payloads.py
    "$PYTHON_BIN" controls/token_logprobs/test_logprobs.py
    "$PYTHON_BIN" process/mechanism_experiments/neutral_serialization_robustness.py --self-test --output-dir "$TMP_RESULTS/neutral"
    "$PYTHON_BIN" tools/verify_code_manifest.py
    ;;
  benchmark)
    cd "$ROOT/core_benchmark"
    poetry install --no-interaction
    mkdir -p analysis/data analysis/plots/1_performance analysis/plots/3_mistakes analysis/plots/4_semantics
    for NB in 1_performance 2_mistake_plot 3_complexity_analysis 4_relabeling 10_names_alignment; do
      poetry run jupyter nbconvert --to notebook --execute \
        --output-dir "$ROOT/_reproduced_benchmark" \
        --ExecutePreprocessor.timeout=-1 "analysis/${NB}.ipynb"
    done
    ;;
  figures)
    cd "$ROOT/core_benchmark"
    poetry install --no-interaction
    poetry run python analysis/plot_figure1_trajectories.py
    poetry run python analysis/regen_performance_boxplot.py
    mkdir -p analysis/plots/4_semantics
    poetry run jupyter nbconvert --to notebook --execute \
      --output-dir "$ROOT/_reproduced_figures" \
      --ExecutePreprocessor.timeout=-1 analysis/4_relabeling.ipynb
    ;;
  process)
    cd "$ROOT/core_benchmark"
    poetry install --no-interaction
    RESULT_LINK="$ROOT/core_benchmark/analysis/mechanism_experiments/results"
    OUT="$ROOT/_reproduced_process"
    rm -rf "$OUT" "$RESULT_LINK"
    cp -R "$ROOT/process/mechanism_experiments/results" "$OUT"
    ln -s "$OUT" "$RESULT_LINK"
    TOKENIZER="$ROOT/resources/o200k_base.tiktoken"
    poetry run python analysis/mechanism_experiments/trace_dynamics.py --tokenizer-file "$TOKENIZER"
    poetry run python analysis/mechanism_experiments/unified_process_models.py --tokenizer-file "$TOKENIZER"
    poetry run python analysis/mechanism_experiments/sequential_transition.py
    poetry run python analysis/mechanism_experiments/sequential_symbolic.py
    poetry run python analysis/mechanism_experiments/production_collapse.py
    poetry run python analysis/mechanism_experiments/order_trace_dynamics.py
    poetry run python "$ROOT/process/mechanism_experiments/neutral_serialization_robustness.py" \
      --self-test --output-dir "$OUT/neutral_serialization"
    rm "$RESULT_LINK"
    ;;
  geometry-fast)
    cd "$ROOT/geometry"
    poetry install --no-interaction
    MD="$ROOT/geometry/final_results/confirmatory_multidimensional_v11_2_sorted_external"
    poetry run python -m analysis.semantic_ambiguity.balanced_item_bootstrap \
      --multidimensional-dir "$MD" --models primary_task_spread \
      --repetitions 200 --sampling-mode balanced_subset --seed 42 --jobs -1 \
      --output-dir "$ROOT/_reproduced_geometry_balanced"
    poetry run python -m analysis.semantic_ambiguity.geometry_block_decomposition \
      --multidimensional-dir "$MD" --number-item-folds 7 --seed 42 --jobs -1 \
      --output-dir "$ROOT/_reproduced_geometry_blocks"
    ;;
  intervention)
    cd "$ROOT/core_benchmark"
    poetry install --no-interaction
    OUT="$ROOT/_reproduced_intervention"
    rm -rf "$OUT"
    cp -R "$ROOT/trace_intervention/results" "$OUT"
    PYTHONPATH="$ROOT/core_benchmark" poetry run python "$ROOT/trace_intervention/run.py" \
      --analyze --output-dir "$OUT"
    ;;
  controls)
    cd "$ROOT/core_benchmark"
    poetry install --no-interaction
    poetry run python "$ROOT/controls/provisional_path_validity/run_validity_audit.py" \
      --responses "$ROOT/process/mechanism_experiments/results/llm_run_outcomes.csv" \
      --use-project-graphs --text-col reasoning --trial-col trial_id \
      --naming-col naming --iterations 2000 --out "$ROOT/_reproduced_path_validity"
    cd "$ROOT/controls/static_assignment_geometry"
    OUT="$ROOT/_reproduced_static_assignment"
    mkdir -p "$OUT"
    cp final_results/embedding_cache.json "$OUT/embedding_cache.json"
    "$ROOT/core_benchmark/.venv/bin/python" validate.py \
      --results "$ROOT/trace_intervention/results" --quick
    "$ROOT/core_benchmark/.venv/bin/python" run_analysis.py \
      --results "$ROOT/trace_intervention/results" --backend openai \
      --model text-embedding-3-large --iterations 2000 --outdir "$OUT"
    ;;
  countermodels)
    cd "$ROOT/core_benchmark"
    poetry install --no-interaction
    poetry run python "$ROOT/tools/verify_countermodel_archive.py"
    RESULT_LINK="$ROOT/core_benchmark/analysis/mechanism_experiments/results"
    OUT="$ROOT/_reproduced_fixed_plan"
    rm -rf "$OUT" "$RESULT_LINK"
    cp -R "$ROOT/countermodels/fixed_plan/results" "$OUT"
    ln -s "$OUT" "$RESULT_LINK"
    poetry run python analysis/mechanism_experiments/run.py
    poetry run python analysis/mechanism_experiments/audit.py
    rm "$RESULT_LINK"
    cd "$ROOT/geometry"
    poetry install --no-interaction
    poetry run python "$ROOT/tools/run_m7_heldout.py" \
      --package-root "$ROOT" --output-dir "$ROOT/_reproduced_m7"
    ;;
  shared-order)
    # GPT-4.1 and Luna under shared orders, offline. Needs Python with numpy and scipy.
    PYTHON_BIN="${PYTHON_BIN:-python3}"
    cd "$ROOT/controls/shared_order"
    "$PYTHON_BIN" orders.py
    "$PYTHON_BIN" replay.py
    "$PYTHON_BIN" luna_intervals.py
    ;;
  gemma4)
    # Gemma 4 replication, offline. Needs Python with numpy, scipy and pandas.
    PYTHON_BIN="${PYTHON_BIN:-python3}"
    cd "$ROOT/gemma4"
    "$PYTHON_BIN" paper_estimate.py
    "$PYTHON_BIN" difficulty_rho.py
    "$PYTHON_BIN" route_audit/check.py
    ;;
  *)
    echo "Usage: $0 {verify|benchmark|figures|process|geometry-fast|intervention|controls|countermodels|shared-order|gemma4}" >&2
    exit 2
    ;;
esac
