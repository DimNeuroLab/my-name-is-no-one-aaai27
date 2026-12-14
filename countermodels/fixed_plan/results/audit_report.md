# Independent input audit

Overall status: **PASS**

## Stored GPT-4.1 CoT runs

- Intended attempts: 1,800
- Runs independently reparsed: 1,786
- Attempts absent from stored files: 14
- Condition-specific maps checked: 180
- Explicit malformed/no-path rows: 100
- Reward mismatches against stored analysis: 0
- Success mismatches against stored analysis: 0

The absent attempts comprise 12 numeric and two names attempts. They cannot be
classified from the stored result rows.

## Fixed-search inputs

- A* paths independently checked: 90
- Valid, non-revisiting solutions collecting every reward: 90
- Invalid solutions: 0

## Neutral-label serialization audit

The current `sorted_nodes_sorted_edges` formatter sorts the relabeled values.
It therefore gives numeric and names conditions different canonical row and
neighbor orders.

- Mean Kendall correlation between numeric and names row order:
  0.010
- Mean fraction of nodes retaining the same row position:
  0.034
- Mean normalized row displacement:
  0.340
- Mean fraction of degree>1 nodes retaining identical neighbor order:
  0.303

Per-graph values are saved in `neutral_serialization_audit.csv`.

The audit uses a separate lightweight path evaluator rather than the
repository's existing Analyzer implementation.
