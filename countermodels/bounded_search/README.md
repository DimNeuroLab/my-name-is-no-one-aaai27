# M1-M7 bounded/noisy countermodel archive

This directory contains the source and stored outputs needed to audit the
complete M1-M7 countermodel sequence. The default package verifier reads the
stored outputs; it does not rerun the expensive searches.

## Inventory

| ID | Role | Source | Stored outputs | Status |
|---|---|---|---|---|
| M1 | Outcome-mixture constructive countermodel | `source/M1/outcome_level_simulations.py` | `results/M1/` | Seeded fit to four aggregate outcomes. |
| M2 | Single-family bounded/noisy planners | `source/M2/` and `source/shared/` | `results/M2/` | Source and outputs. |
| M3 | Joint bounded/noisy fit | `source/M3/` and `source/shared/` | `results/M3/` | Source and outputs. |
| M4 | Numeric-to-Names transformation | `source/M4/` and `source/shared/` | `results/M4/` | Source and outputs. |
| M5 | Both-representations-noisy fit | `source/M5/`, `source/M4/`, and `source/shared/` | `results/M5/` | Source and outputs. |
| M6 | Dynamic bounded mechanisms | `source/M6/` | `results/M6/` | Source and outputs; only filesystem paths were made package-relative. |
| M7 | Graph-held-out validation | `source/M7/` | `results/M7/` | Source and outputs; only filesystem paths were made package-relative. |

`provenance/ORIGINAL_SOURCE_SHA256.tsv` records the hashes of the original
scripts and of the versions included here. `configs/EFFECTIVE_RUN_SETTINGS.tsv` records the effective
parameter counts, seeds, repetitions, and objectives inferred from the frozen
outputs. Inferred commands are not presented as original shell history.

## Fast audit

From the package root:

```bash
python tools/verify_countermodel_archive.py
```

This checks that M1-M7 and the fixed-plan countermodel are present and verifies
the headline stored values.

## Rerunning selected analyses

Install the core environment first:

```bash
cd core_benchmark
poetry install --no-interaction
cd ..
```

M1 outcome-mixture model:

```bash
core_benchmark/.venv/bin/python \
  countermodels/bounded_search/source/M1/outcome_level_simulations.py \
  --results-root core_benchmark/results \
  --output-dir _reproduced_m1 --seed 42 --iterations 2000
```

M2 grid (expensive):

```bash
PYTHONPATH=countermodels/bounded_search/source/shared \
core_benchmark/.venv/bin/python \
  countermodels/bounded_search/source/M2/run_mechanism_simulations.py \
  --project-root core_benchmark --output-dir _reproduced_m2
```

M3-M5 are stochastic searches and can be rerun with the effective settings in
`configs/EFFECTIVE_RUN_SETTINGS.tsv`. Their scripts default to the package's
`core_benchmark/` tree after the portability edit. M6 writes to
`_reproduced_m6/`. M7 writes to `_reproduced_m7/` and is also exposed through
`tools/run_m7_heldout.py`.

## Fixed-plan countermodel

The complementary post-search construction is in `../fixed_plan/`. It fixes one
successful A*-derived path per graph across representations and applies
truncation, label substitution, or legal-neighbor diversion afterward. The
fixed-plan audit validates all 90 canonical paths. Diversion selects another
unvisited legal neighbor and then continues through the original intended
sequence; it does not trigger replanning.
