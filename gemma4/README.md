# Gemma 4 replication

The Names penalty in five sizes of the open-weight Gemma 4 family, including a
condition where names keep the numbers' order, so that only the labels differ.

## Design

- Models: Google's instruction-tuned Gemma 4 weights (bf16) at five sizes: E2B, E4B, 12B, 26B-A4B (MoE)
  and 31B, served locally with vLLM through its OpenAI-compatible API.
- Modes: Predict and CoT (the paper's two prompting strategies) and, where available, native Thinking
  (Predict prompt with the model's thinking mode on). 13 size x mode conditions.
- Namings, all with the description order "sorted rows, sorted neighbours":
  - `Numeric` (folder `random_naming`): numeric identifiers, as in the paper;
  - `NamesNumOrder` (`names_numeric_order_naming`): people names placed in the numbers' order;
  - `Names` (`names_naming`): people names sorted alphabetically, as in the paper.
- 90 ThinkAhead graphs; prompt wordings 0-9 (26B MoE Predict/CoT, 31B CoT and 31B Thinking: wordings 0-1).
- Decoding: temperature 0.1, output limit 20,000 tokens, no caching.
- Runs: 26,454 scored runs, collected 21-28 October 2026.

## Files

- `data/results/`: stored scored outputs, one folder per model, mode, naming and prompt
  (`path_analysis_results_*.csv`: scored paths; `results_*.csv`: parsed path, finish reason, token count and
  run configuration). Reasoning text is not included here; the 31B Thinking outputs with reasoning text
  are in `route_audit/`. The inference launcher is not included; every run's settings are stored in its
  `results_*.csv`.
- `build_runs.py`: builds `data/runs.csv`, one row per run.
- `paper_estimate.py`: the estimate printed in the paper and supplement (wordings 0-1, graph bootstrap).
- `analyze.py`: per-condition contrasts and pooled estimates over all available wordings, written to
  `results/`.
- `difficulty_rho.py`: graph-difficulty correlation with the human profile (supplement table "gemma-rho"),
  written to `results/difficulty_rho.csv`.
- `route_audit/`: 31B Thinking outputs with reasoning text, and the check behind the supplement's count of
  complete legal routes inside unusable answers. Among answers that hit the output limit without a
  usable path, the reasoning already contains a complete legal route in 28 of 36 Names (numbers' order)
  and 2 of 12 Numeric answers (`audit_31B.csv` links each case to its text span); native scores are
  unchanged. The folder also holds the trial table for wordings 0-1 (`trials_long.csv`) and the settings
  of all 78 runs for those wordings (`run_settings.csv`). Its `difficulty_*.csv` files use wordings 0-1
  only; the supplement's table uses `difficulty_rho.py`. The scripts in `route_audit/stages/` build the
  joined case table that `check.py` reproduces.

```bash
python build_runs.py
python paper_estimate.py   # standard library only, about 1 minute
python analyze.py
python difficulty_rho.py
python route_audit/check.py   # needs numpy and scipy
```

Requires `numpy`, `pandas`, `scipy`; the mixed model additionally needs `statsmodels`.

## Main result

**As reported in the paper** (`paper_estimate.py`; wordings 0 and 1, which were run for all 13 conditions):
Names in the numbers' order minus Numeric, mean of the 13 condition differences, **-6.54 reward points**,
95% CI [-8.46, -4.58] (90 graphs resampled 10,000 times, conditions fixed, `random.Random(0)`), lower in
11 of 13 conditions. Alphabetical Names minus Numeric: -8.09, lower in 12 of 13.

**All available wordings** (`analyze.py`; ten wordings for nine conditions): -6.44, lower in 12 of 13
conditions; 95% CIs [-9.12, -4.10] (bootstrap over conditions), [-8.17, -4.75] (bootstrap over graphs),
[-9.26, -3.63] (crossed mixed model). Alphabetical Names minus Numeric: -8.70.

## Caveats

- Numeric and Names runs were collected in separate sessions.
- All runs used a 20,000-token output limit; most runs without a usable path reached that limit.
- Outside Thinking mode, runs block the thinking-channel token (`logit_bias {"100": -100}` in the stored
  run configuration). Seven of the 98 Numeric prompt jobs ran without this block (wording 1 in seven
  conditions); the Names jobs all had it. This is disclosed in the supplement.
- Gemma's Predict mode often reasons before answering, so the Predict/CoT contrast is not as clean as for
  GPT-4.1. These runs test relabeling sensitivity, not the CoT-specific pattern of the paper.
