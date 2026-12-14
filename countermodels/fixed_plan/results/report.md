# Mechanism analysis: reproducible results

Generated with seed `20260723` using 500 Monte Carlo repetitions per graph, corruption probability, and forced-final state.

## Stored LLM outcomes

| Encoding | Runs | Reward | Success | Unusable |
|---|---:|---:|---:|---:|
| Numeric | 888 | 76.4% | 35.9% | 0.0% |
| Names | 898 | 63.8% | 23.7% | 11.1% |

The intended design contains 900 attempts per encoding. The table summarizes
the 888 numeric and 898 names rows that were actually stored. Thus numeric
0.0% means no explicit unusable row among recorded attempts; 12 numeric and
two names attempts are unrecorded. The benchmark reward reported in the paper (76.3% for
Numeric) comes from `core_benchmark/data/perf_summary.csv`; this table uses only the stored rows.

## Early-reasoning continuity

The first arrow-delimited candidate path was extractable in 1,645 substantive traces. The main exploratory comparison uses 748 numeric/name run pairs spanning 90 graphs and averages prompt variants within graph before inference.

Normalized longest-common-subsequence retention fell from 0.804 under numeric labels to 0.764 under names (difference -0.040, graph-bootstrap 95% CI [-0.076, -0.004], paired Wilcoxon unadjusted p=0.0388; Holm p across the three continuity operationalizations=0.1165). Restricting both members of a pair to graph-valid early candidates gives -0.044 (p=0.0349).

This is exploratory evidence of weaker continuity, not a direct observation of an internal state. The LCS contrast does not survive correction across the three reasonable continuity operationalizations; the stricter edge-retention contrast is also directionally negative but not conventionally significant. The extraction rule sees explicit candidate paths only, and the completed-trace restriction is selective because unusable names runs have no stored substantive trace.

## Fixed-search corruption controls

A* produced a successful path for every graph. Search and its path were held fixed. After search, three alternative corruption processes were fit separately for each encoding: prefix truncation, node-label substitution, and diversion to another valid neighbor. Each has a general step-error probability and an additional probability of corruption at the transition to the final reward. The unusable-response probability is estimated directly from the training fold.

On the full data, truncation and label substitution reproduce reward and success within 0.6 percentage points. Neighbor diversion reproduces the direction and approximate size of the names penalty but fits less closely (across all controls, largest absolute reward error 4.3%; largest success error 2.5%). These are diagnostic counterexamples, not parsimonious cognitive models.

Five-fold evaluation asks the stronger question: after parameters are fit on training graphs, do the controls identify which held-out graphs are difficult for GPT-4.1 CoT?

| Corruption | Encoding | Held-out reward rho | Within-stratum rho | Hard-graph AUC | Reward MAE |
|---|---|---:|---:|---:|---:|
| label_substitution | Names | +0.428 | +0.307 | 0.749 | 13.2% |
| label_substitution | Numeric | +0.339 | +0.173 | 0.651 | 12.0% |
| neighbor_diversion | Names | +0.151 | -0.022 | 0.573 | 14.7% |
| neighbor_diversion | Numeric | +0.002 | -0.010 | 0.509 | 13.9% |
| truncate | Names | +0.441 | +0.323 | 0.753 | 13.1% |
| truncate | Numeric | +0.357 | +0.244 | 0.648 | 11.8% |

Held-out behavior differs sharply across controls: absolute reward-rank correlations range from 0.002 to 0.441. Truncation and label substitution retain moderate graph-level predictive information, while neighbor diversion is near chance for numeric labels and weak for names. The proposed blanket claim that the symbolic controls do not predict held-out failures is therefore not supported. The supported claim is that matching aggregate outcomes alone does not identify the process; held-out graph structure provides additional discrimination.

For context, GPT-4.1 CoT's reward profile has split-half graph-level reliability of approximately 0.747 under numeric labels and 0.578 under names (mean across first/last-five and odd/even prompt splits). The best symbolic controls therefore recover some, but not all, of the reproducible graph ranking.

## Interpretation boundary

Representation change clearly alters completion. It is also associated with weaker early-to-final continuity on one exploratory measure, although that result is not multiplicity-robust. Distinct fixed-search corruption accounts can mimic average effects but differ in held-out prediction. These controls do not establish that the LLM literally runs A*, nor that corruption occurs at any one modeled location.

## Runtime environment

- Python: `3.12.6`
- Platform: `macOS-15.7.7-x86_64-i386-64bit`
- NumPy: `2.3.3`
- pandas: `2.3.3`
- SciPy: `1.16.2`
