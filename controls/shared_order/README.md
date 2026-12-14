# Shared-order control (GPT-4.1 and Luna)

In the main experiment, rows and neighbours are sorted by their identifiers, so Numeric and Names
labels are listed in different orders. This control gives both label sets the same printed order, so
only the labels differ.

```bash
python orders.py          # rebuilds and checks all 1,620 requests and their orders
python replay.py          # GPT-4.1 analysis and the Luna results table, from the raw answers
python luna_intervals.py  # the three Luna label gaps with the supplement's intervals
```

Python 3.10+ with `numpy` and `scipy` (`requirements.txt`). Nothing here sends a model request;
outputs that are not already stored go to `recomputed/`.

## Design

- All 90 graphs, task wording 1, three repeats per graph, temperature 0.1, 5,000-token output limit;
  1,620 requests per model.
- Two shared random orders (A and B) fix row, neighbour and reward-list positions for both label sets.
  A third arm sorts by identifier, as in the main experiment.
- `fixed_neutral_order_1620_historical_prompt/`: prompt template, graphs and label maps, order design
  (seed 20261027), the full request plan, `experiment.py` (collection and scoring) and `analyze.py`
  (graph bootstrap, seed 20261028, 10,000 draws). See its README.

## GPT-4.1 (`gpt-4.1-2025-04-14`, chain of thought)

Raw answers and explicit orders: `ordering_live_20261027/`. Reward in percent (`summary.csv`); the 95%
interval is a graph-paired bootstrap, given for the pooled shared orders only.

| Order | n per label | Numeric | Names | Names - Numeric |
|---|---|---|---|---|
| Shared A | 270 | 69.04 | 62.30 | -6.74 |
| Shared B | 270 | 67.36 | 62.70 | -4.66 |
| Shared, pooled | 540 | 68.20 | 62.50 | -5.71 [-9.77, -1.66] |
| Identifier-sorted | 270 | 70.02 | 63.34 | -6.68 |

Responses that hit the output limit without a usable path score zero: 73 of 540 (Numeric) and 79 of
540 (Names) under the shared orders.

## Luna (`gpt-6-luna`)

Three configurations with the same design: answer only (`luna_none_answer_only_1620_20261101/`),
visible chain of thought (`luna_none_visible_1620_20261101/`) and private reasoning at low effort
(`luna_low_ordering_1620_20261031/`). Of 4,860 requests, 4,841 returned a response; the 19 request
errors are kept as missing, not scored as zero.

`luna_analysis/` holds the analysis and validation scripts and the results table
(`luna_three_conditions_20261101/FULL_RESULTS.tsv`; the supplement reports the `pooled_neutral` rows).
The `run_luna_*.py` scripts are the collection scripts, kept for reference; running them sends paid
requests.

Notes on reading the Luna results:

- Each row of `FULL_RESULTS.tsv` is a view of the same responses (order A, order B, pooled, sorted,
  all orders), not a separate run. The sorted arm should not be pooled with the shared orders.
- Missing responses are never scored as zero. For visible chain of thought, 14 shared-order requests
  returned no response (12 Names, 2 Numeric), so its label gap is reported as bounds (each missing
  reward set to 0 or 1), [-4.24, -1.65] points, rather than a single estimate.
- The three configurations differ in more than reasoning (output instructions, temperature setting,
  collection date), so differences between configurations are descriptive, not effects of reasoning
  effort alone.
