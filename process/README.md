# Generated-CoT process analyses

The executable analysis scripts are under `mechanism_experiments/`; stored outputs are under `mechanism_experiments/results/`. Set `PYTHONPATH` to `core_benchmark` when executing scripts that import the benchmark package.

## Neutral-serialization robustness diagnostics

`neutral_serialization_robustness.py` uses only the stored GPT-4.1 CoT outcomes and the existing 90-graph serialization audit. All reward contrasts are first matched by graph and task description. It produces secondary diagnostics for: (i) associations between the measured amount of Numeric--Names reordering and graph-level reward differences, (ii) paired reward differences for each of the ten task descriptions, and (iii) paired differences under adjacency-list and incident-sentence rendering. It does not make model calls and does not identify a label-only causal effect.

```bash
python process/mechanism_experiments/neutral_serialization_robustness.py --self-test
```

Outputs:

- `results/neutral_serialization_outcome_associations.csv`
- `results/neutral_prompt_variant_gaps.csv`
- `results/neutral_rendering_format_gaps.csv`
- `results/neutral_serialization_robustness_summary.md`

Interpretive boundary: the diagnostics show no association between larger measured solution-neutral reorderings and larger observed reward penalties, and the negative point estimate appears across all stored prompt wordings and both renderings. Together with the existing factorial and static-assignment controls, this indicates that incidental non-task-aligned reordering does not appear to be a critical explanation of the representation effect. The matched shared-order run that isolates the labels is in `controls/shared_order/`.
