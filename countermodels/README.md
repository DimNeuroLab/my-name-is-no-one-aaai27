# Constructive countermodels

- `bounded_search/` contains the complete M1-M7 archive: outcome-only,
  bounded/noisy search, representation-transform, dynamic-mechanism, and
  graph-held-out analyses.
- `fixed_plan/` contains the complementary post-search truncation,
  substitution, and legal-neighbor-diversion countermodels, together with the
  canonical-path audit and stored cross-validation outputs.

Run `python tools/verify_countermodel_archive.py` from the package root for a
fast presence and headline-value audit. `./run_all.sh countermodels` performs
that audit, reruns the fixed-plan path validation, and reruns M7 held-out
validation; it does not repeat every expensive stochastic M1-M6 search.
