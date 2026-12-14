# Neutral-serialization robustness diagnostics

These are secondary stored-data diagnostics. They do not make new model calls,
do not hold a neutral printed order fixed across label classes, and therefore do
not identify a label-only causal effect. All reward contrasts are first matched
by graph and task description.

## Reordering magnitude and graph-level reward gap

Across 90 graphs, none of the four measured amounts of Numeric--Names
reordering was associated with the matched graph-mean Names-minus-Numeric
reward gap:

- row-order Kendall tau: rho=-0.010, raw p=0.926, Holm p=1.000.
- same row-position fraction: rho=0.078, raw p=0.466, Holm p=1.000.
- mean normalized row displacement: rho=0.042, raw p=0.691, Holm p=1.000.
- same neighbor-order fraction: rho=0.125, raw p=0.240, Holm p=0.961.

The tests are exploratory and have limited power for small or non-monotone
effects. They support the narrower statement that larger measured reorderings
did not accompany larger observed penalties. Together with the existing
aligned-order and static-assignment controls, the available evidence does not
indicate that incidental solution-neutral reordering is a critical driver of
the representation effect.

## Prompt-wording consistency

The paired reward point estimate was negative for all ten task descriptions,
ranging from -20.1 to -5.4 percentage points. Individual
prompt rows, matched graph counts, bootstrap intervals, and no-usable-path rates
are in `neutral_prompt_variant_gaps.csv`.

## Rendering-format consistency

- Adjacency-list prompts: matched reward gap
  -11.9 points; Names no-usable-path
  rate 12.0%.
- Incident-sentence prompts: matched reward gap
  -13.3 points; Names no-usable-path
  rate 10.3%.
- Numeric recorded responses had a 0% no-usable-path rate in both formats.

The two formats are determined by task-description parity and are not an
independently randomized formatting intervention. The result therefore shows
consistency across the two stored renderings, not a causal format comparison.
