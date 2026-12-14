#!/usr/bin/env python3
from __future__ import annotations
from pathlib import Path
import math
import pandas as pd

ROOT = Path(__file__).resolve().parent
checks: list[tuple[str, float, float, float]] = []

def check(name: str, actual: float, expected: float, tol: float = 1e-6) -> None:
    if not math.isfinite(float(actual)) or abs(float(actual) - expected) > tol:
        raise AssertionError(f"{name}: expected {expected} +/- {tol}, got {actual}")
    checks.append((name, float(actual), expected, tol))

perf = pd.read_csv(ROOT/'core_benchmark/data/perf_summary.csv').set_index('model_name')
check('GPT-4.1 direct reward percent', perf.loc['gpt-4.1-2025-04-14_Predict','mean_perf_pct'], 56.917278, 1e-5)
check('GPT-4.1 CoT reward percent', perf.loc['gpt-4.1-2025-04-14_CoT','mean_perf_pct'], 76.272993, 1e-5)
check('o3 reward percent', perf.loc['o3-2025-04-16_Reasoning','mean_perf_pct'], 99.693500, 1e-5)
check('GPT-5-mini reward percent', perf.loc['gpt-5-mini-2025-08-07_Reasoning','mean_perf_pct'], 96.582063, 1e-5)

hp = pd.read_csv(ROOT/'results/high_powered_call_accounting.csv').set_index('representation')
check('Names recorded attempts', hp.loc['Names','recorded_calls'], 898, 0)
check('Names responses without usable path', hp.loc['Names','without_usable_path'], 100, 0)
check('Numeric recorded attempts', hp.loc['Numeric','recorded_calls'], 888, 0)
check('Numeric responses without usable path', hp.loc['Numeric','without_usable_path'], 0, 0)
check('Names reward', hp.loc['Names','reward_mean'], 0.638241, 1e-6)
check('Names completed-only reward', hp.loc['Names','usable_path_reward_mean'], 0.718221, 1e-6)

tr = pd.read_csv(ROOT/'process/mechanism_experiments/results/trace_comparisons.csv')
for metric, num, names in [
    ('invalid_candidate_fraction', .078474, .074325),
    ('candidate_repetition_fraction', .238658, .322622),
    ('candidate_churn', .705898, .646166),
]:
    r=tr[tr.metric.eq(metric)].iloc[0]
    check(f'{metric} Numeric', r.numeric_mean, num, 1e-6)
    check(f'{metric} Names', r.names_mean, names, 1e-6)

prefix = pd.read_csv(ROOT/'process/mechanism_experiments/results/unified_early_prediction_metrics.csv')
for tok, rg, auc in [(768,.043005,.070504),(1024,.061212,.079064)]:
    r=prefix[(prefix.prefix_tokens.eq(tok)) & (prefix.feature_set.eq('early_trace_gain'))].iloc[0]
    check(f'{tok} token reward-rank gain', r.reward_spearman, rg, 1e-6)
    check(f'{tok} token failure-AUC gain', r.severe_failure_auc, auc, 1e-6)

order = pd.read_csv(ROOT/'process/mechanism_experiments/results/order_trace_factorial_contrasts.csv')
for naming, exp in [('random_naming',-.244186),('names_naming',-.401163)]:
    r=order[(order.naming.eq(naming)) & (order.contrast.eq('aligned_node_main_effect'))].iloc[0]
    check(f'{naming} aligned-row sustained recurrence effect', r.estimate, exp, 1e-6)
check('complete graphs in serialization recurrence analysis', order.iloc[0].n_graphs, 86, 0)

geom = pd.read_csv(ROOT/'geometry/final_results/confirmatory_multidimensional_v11_2_sorted_external/multidimensional_task_spread_comparison.csv')
r=geom[geom.model.eq('primary_task_spread')].iloc[0]
check('task-spread beta', r.posterior_mean, -.227395, 1e-6)
check('task-spread odds ratio', r.odds_ratio, .796606, 1e-6)
bal = pd.read_csv(ROOT/'geometry/final_results/balanced_item_v11_3_sorted_external/balanced_item_bootstrap_summary.csv')
r=bal[bal.model.eq('primary_task_spread')].iloc[0]
check('balanced median beta', r.median_posterior_mean, -.262461, 1e-6)
check('balanced fraction negative', r.fraction_negative, .985, 1e-9)

first = pd.read_csv(ROOT/'geometry/final_results/cot_first_repetition_v11_8_1_early3/first_repetition_pair_bootstrap.csv')
r=first[first.outcome.eq('first_exact_repetition_any')].iloc[0]
check('matched exact recurrence gap', r.people_minus_numbers, .164122, 1e-6)
matched = pd.read_csv(ROOT/'geometry/final_results/cot_first_repetition_robustness_v11_8_2_early3/first_repetition_matched_pair_models.csv').iloc[0]
check('recurrence-discordant spread odds ratio', matched.odds_ratio__spread_delta_people_minus_numbers, 1.301471, 1e-6)
check('recurrence-discordant pairs', matched.discordant_pairs_used, 249, 0)

static = pd.read_csv(ROOT/'controls/static_assignment_geometry/final_results/regression_results.csv')
valid = static[static.p_permutation.notna()]
check('valid static-assignment permutation tests', len(valid), 180, 0)
check('minimum within-outcome Holm p', valid.p_holm.min(), .1874062968515742, 1e-12)
check('minimum global Holm p', valid.p_holm_global.min(), 1.0, 1e-12)

pv = pd.read_csv(ROOT/'controls/provisional_path_validity/results/per_response.csv')
for cond, expected in [('Names',.06754020920031492),('Numeric',.07067055393586005)]:
    g=pv[pv.condition.eq(cond)]
    check(f'{cond} independent candidate invalidity', g.candidate_invalid_paths.sum()/g.candidate_n_paths.sum(), expected, 1e-12)
logpt = pd.read_csv(ROOT/'controls/token_logprobs/final_results/paired_tests.csv')
r = logpt[logpt.measure.eq('emitted_adjacent_rate')].iloc[0]
check('Names emitted legal-neighbor rate', r.names_mean, .993779789068729, 1e-12)
check('Numeric emitted legal-neighbor rate', r.numeric_mean, .9956627563717675, 1e-12)
r = logpt[logpt.measure.eq('mean_adjacency_mass')].iloc[0]
check('Names legal-neighbor probability mass', r.names_mean, .9937855045756854, 1e-12)
check('Numeric legal-neighbor probability mass', r.numeric_mean, .9955399395523689, 1e-12)
check('legal-mass paired difference', r.mean_diff, -.0019043518438606791, 1e-12)
check('legal-mass Holm p', r.p_holm, .5697715114244288, 1e-12)

m1 = pd.read_csv(ROOT/'countermodels/bounded_search/results/M1/model_comparison.csv')
r = m1[m1.family.eq('combined')].iloc[0]
check('M1 combined no-path rate', r['no_path'], .11373873873873874, 1e-12)
check('M1 combined reward', r['reward_all'], .635267634809411, 1e-12)
check('M1 combined completed reward', r['reward_completed'], .7167949932792337, 1e-12)
check('M1 combined success', r['success'], .2713963963963964, 1e-12)

m3 = pd.read_csv(ROOT/'countermodels/bounded_search/results/M3/final_ranking.csv').sort_values('rank').iloc[0]
check('joint bounded planner reward percent', m3.reward_mean, 64.435185, 1e-6)
check('joint bounded planner no-path rate', m3.no_path_rate, .077778, 1e-6)
m4 = pd.read_csv(ROOT/'countermodels/bounded_search/results/M4/final_ranking.csv').sort_values('rank').iloc[0]
check('M4 Numeric reward percent', m4.before_reward_mean, 76.22619047619047, 1e-10)
check('M4 Names reward percent', m4.after_reward_mean, 63.32605820105821, 1e-10)
check('M4 completed reward change', m4.delta_reward_completed_mean, -4.984375, 1e-12)
check('M4 no-path change', m4.delta_no_path_rate, .1111111111111111, 1e-12)
check('M4 graph correlation', m4.rho_after_vs_before, .46590207429603475, 1e-12)
m5 = pd.read_csv(ROOT/'countermodels/bounded_search/results/M5/final_ranking.csv').sort_values('rank').iloc[0]
check('M5 Numeric reward percent', m5.before_reward_mean, 76.32671957671958, 1e-10)
check('M5 Names reward percent', m5.after_reward_mean, 61.91997354497354, 1e-10)
check('M5 Numeric no-path rate', m5.before_no_path_rate, .0055555555555555, 1e-12)
check('M5 Names no-path rate', m5.after_no_path_rate, .1129629629629629, 1e-12)
check('M5 graph correlation', m5.rho_after_vs_before, .3848546440184368, 1e-12)
m6 = pd.read_csv(ROOT/'countermodels/bounded_search/results/M6/aggregate_ranking.csv').iloc[0]
check('M6 best dynamic reward', m6.reward, .4428483245149911, 1e-12)
check('M6 best dynamic success', m6.success, .05185185185185184, 1e-12)
m6cv = pd.read_csv(ROOT/'countermodels/bounded_search/results/M6/cv_summary.csv')
r = m6cv[(m6cv.model.eq('selected_new_mechanism')) & (m6cv.metric.eq('reward'))].iloc[0]
check('M6 held-out reward R2', r.r2, -.9385560070119636, 1e-12)
m7 = pd.read_csv(ROOT/'countermodels/bounded_search/results/M7/cv_summary.csv')
r=m7[(m7.model.eq('selected_mechanism')) & (m7.metric.eq('reward'))].iloc[0]
check('M7 reward R2', r.r2_mean, -2.457541, 1e-6)
fixed = pd.read_csv(ROOT/'countermodels/fixed_plan/results/symbolic_cv_metrics.csv')
r=fixed[(fixed.mechanism.eq('truncate')) & (fixed.naming.eq('names_naming'))].iloc[0]
check('fixed-plan truncation held-out reward rho', r.reward_spearman_rho, .440794, 1e-6)
check('fixed-plan truncation hard-graph AUC', r.hard_graph_auc, .752525, 1e-6)

inter = pd.read_csv(ROOT/'trace_intervention/results/cell_means.csv')
def mean_outcome(outcome, branch, condition=None):
    x=inter[(inter.outcome.eq(outcome)) & (inter.branch.eq(branch))]
    if condition is not None: x=x[x.condition.eq(condition)]
    return x.value.mean()
check('no-insertion Names-Numeric reward gap', mean_outcome('reward','none','Names')-mean_outcome('reward','none','Numeric'), -.112698, 1e-6)
check('pooled control continuation recurrence', mean_outcome('continuation_repetition_fraction','control'), .242542, 1e-6)
check('pooled state-summary continuation recurrence', mean_outcome('continuation_repetition_fraction','state_anchor'), .134913, 1e-6)
check('Names true-move final inclusion increase', mean_outcome('hint_edge_in_answer','partial_rescue','Names')-mean_outcome('hint_edge_in_answer','control','Names'), .222222, 1e-6)
check('fabricated edge final-answer rate', mean_outcome('false_edge_in_answer','false_connection'), .041667, 1e-6)

print(f'PASS: {len(checks)} headline checks')
for name, actual, _, _ in checks:
    print(f'  {name}: {actual:.9g}')
