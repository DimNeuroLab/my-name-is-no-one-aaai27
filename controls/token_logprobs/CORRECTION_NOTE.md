# Token-logprob correction and reproducibility note

The submitted summaries use the model tokenizer (`o200k_base`) to resolve each
rendered graph label through its first content-bearing token. A string-prefix
fallback incorrectly treated a complete numeric token such as `13` as if it
were an unresolved prefix of other numeric labels. That one-sided artifact
produced the obsolete `.9877 Names / .9192 Numeric` legal-neighbor probability
mass comparison.

The corrected exact-token analysis gives:

- legal-neighbor probability mass: **.9937855 Names / .9955399 Numeric**;
- emitted next-node legality: **.9937798 Names / .9956628 Numeric**;
- paired legal-mass difference: **-.0019044**, 95% bootstrap interval
  **[-.0053149, .0010914]**, permutation `p=.2849`, Holm `p=.5698`.

`final_results/paired_tests.csv`, `per_call.csv`, `per_graph.csv`, and
`tokenizer_diagnostics.csv` are the corrected outputs. The tokenizer resolver
and regression tests are in `logprobs/tokenization.py` and
`test_logprobs.py`.

The raw API top-20 logprob archive is not bundled because it is 856,384,274
bytes. Its provenance is recorded in `RAW_LOGPROBS_PROVENANCE.tsv`. The compact
submitted tables are sufficient to verify every reported value; recollecting
raw logprobs would require new proprietary API calls.
