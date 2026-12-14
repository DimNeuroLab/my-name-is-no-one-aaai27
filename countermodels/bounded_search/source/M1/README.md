# M1 outcome-mixture countermodel

`outcome_level_simulations.py` applies five generic disturbance families to
stored Numeric-like outcomes: uniform noise, early stopping, no-path failure,
depth-dependent branch skipping, and their combination. A seeded random search
selects the best configuration for four aggregate Names targets.

Run from the package root:

```bash
python countermodels/bounded_search/source/M1/outcome_level_simulations.py \
  --results-root core_benchmark/results \
  --output-dir countermodels/bounded_search/results/M1 \
  --iterations 2000 --seed 42
```

The model is constructive. It tests whether generic outcome disturbances can
approximate reward, completed reward, success, and no-usable-path rates without
performing graph search. It does not model mistake depth or graph-difficulty
correlations.
