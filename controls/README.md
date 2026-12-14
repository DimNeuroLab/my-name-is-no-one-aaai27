# Local and static controls

This directory contains:

- the independent provisional-path validity audit;
- corrected token-logprob summaries using exact `o200k_base` first-token
  resolution, with unit tests and raw-data provenance;
- the corrected static assignment-geometry analysis with its embedding cache
  and globally corrected result table.
- `shared_order/`: the shared-order control, in which Numeric and Names labels
  appear in the same printed order (GPT-4.1 and Luna; see its README).

The raw top-20 token-logprob JSONL is intentionally not bundled because of its
size; `token_logprobs/RAW_LOGPROBS_PROVENANCE.tsv` records its checksum. The
submitted compact tables verify all reported token-logprob values without new
model calls.
