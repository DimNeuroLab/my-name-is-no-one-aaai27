#!/usr/bin/env python3
"""Offline graph-paired analysis. Requires numpy; never makes API requests."""
import argparse
import csv
import json
from pathlib import Path
import re
import numpy as np
import experiment as e


def route_features(text, graph, label):
    # Exploratory extractor, not a claim of equivalence to the historical detector.
    reasoning = re.split(r'\[\[\s*##\s*solution_path\s*##\s*\]\]', text, maxsplit=1, flags=re.I)[0]
    labels = sorted((str(x) for x in graph['labels'][label]), key=len, reverse=True)
    token = '(?:' + '|'.join(re.escape(x) for x in labels) + ')'
    arrow = r'\s*(?:->|=>|→|⇒)\s*'
    pattern = re.compile(r'(?<!\w)' + token + '(?:' + arrow + token + r'){2,}(?!\w)')
    mapping = {str(x): i for i, x in enumerate(graph['labels'][label])}
    routes = []
    for match in pattern.finditer(reasoning):
        route = tuple(mapping[x.strip()] for x in re.split(arrow, match.group()))
        if len(set(route)) >= 3:
            routes.append(route)
    seen, repeats = set(), 0
    for route in routes:
        repeats += route in seen
        seen.add(route)
    return {'candidate_count': len(routes), 'candidate_coverage': bool(routes),
            'exact_candidate_returns': repeats,
            'candidate_recurrence_fraction': repeats / len(routes) if routes else None}


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(matrix, draws, rng):
    """Rows are graphs; columns are numeric reward and names reward."""
    means = matrix.mean(axis=0)
    boots = matrix[rng.integers(len(matrix), size=(draws, len(matrix)))].mean(axis=1)
    gap = means[1] - means[0]
    shortfall = (1-means[1]) / (1-means[0]) if means[0] < 1 else None
    ratios = np.divide(1-boots[:, 1], 1-boots[:, 0],
                       out=np.full(draws, np.nan), where=(1-boots[:, 0]) > 1e-12)
    finite = ratios[np.isfinite(ratios)]
    return {'n_graphs': len(matrix), 'numeric_reward': float(means[0]), 'names_reward': float(means[1]),
            'names_minus_numeric_pp': float(100*gap),
            'gap_95pct_ci_pp': (100*np.quantile(boots[:, 1]-boots[:, 0], [.025, .975])).tolist(),
            'reward_shortfall_ratio_names_over_numeric': float(shortfall) if shortfall is not None else None,
            'shortfall_ratio_95pct_ci': np.quantile(finite, [.025, .975]).tolist() if len(finite) else None,
            'undefined_ratio_bootstrap_draws': int(draws-len(finite))}


def analyze(plan_dir, run_dir, out, draws=None):
    config, graphs, plan = e.prepare(plan_dir)
    if (run_dir / 'plan_metadata.json').exists():
        assert e.read_json(run_dir / 'plan_metadata.json') == e.read_json(plan_dir / 'metadata.json')
    out.mkdir(parents=True, exist_ok=True)
    byid = {g['graph_id']: g for g in graphs}
    rows, missing, errors, scores = [], [], [], {}
    for c in plan:
        p = run_dir / 'calls' / c['call_id']
        if not (p / 'result.json').exists():
            missing.append({'call_id': c['call_id'], 'state': 'interrupted_or_unknown' if p.exists() else 'not_attempted'})
            continue
        r = e.read_json(p / 'result.json')
        assert all(r[k] == c[k] for k in ('call_id', 'graph_id', 'policy', 'label', 'repeat', 'request_sha256'))
        saved_request = e.read_json(p / 'request.json')
        assert saved_request == c and e.digest(saved_request['request']) == c['request_sha256']
        text = (p / 'output.txt').read_text()
        # Re-score saved output, independently of collection-time derived values.
        scored = e.score(text, byid[c['graph_id']], c['label'])
        features = route_features(text, byid[c['graph_id']], c['label'])
        row = {k: c[k] for k in ('call_id', 'graph_id', 'policy', 'label', 'repeat')}
        row.update(status=r['status'], finish_reason=r['finish_reason'], output_characters=len(text), **scored, **features)
        rows.append(row)
        if r['status'] == 'completed':
            scores[c['graph_id'], c['policy'], c['label'], c['repeat']] = scored
        else:
            errors.append({'call_id': c['call_id'], 'status': r['status'], 'error': r['error']})
    write_csv(out / 'call_outcomes.csv', rows)
    condition_rows = []
    for policy in e.POLICIES:
        for label in e.LABELS:
            completed = [r for r in rows if r['policy'] == policy and r['label'] == label and r['status'] == 'completed']
            n = len(completed)
            condition_rows.append({'policy': policy, 'label': label, 'planned': 270, 'completed_api_responses': n,
               'missing_or_transport_error': 270-n,
               'mean_reward_completed_api': sum(r['reward'] for r in completed)/n if n else None,
               'success_rate_completed_api': sum(r['complete_success'] for r in completed)/n if n else None,
               'unusable_path_rate_completed_api': sum(r['unusable_path'] for r in completed)/n if n else None,
               'length_finish_rate_completed_api': sum(r['finish_reason'] == 'length' for r in completed)/n if n else None,
               'conservative_intended_attempt_reward_missing_zero': sum(r['reward'] for r in completed)/270})
    write_csv(out / 'condition_summary.csv', condition_rows)
    # Common complete graphs preserve pairing across every policy and all repetitions.
    common = [g['graph_id'] for g in graphs if all((g['graph_id'], p, l, rep) in scores
               for p in e.POLICIES for l in e.LABELS for rep in range(3))]
    report = {'planned_calls': 1620, 'completed_api_responses': len(scores), 'missing_calls': missing,
              'transport_errors': errors, 'complete_graphs': len(common),
              'status': 'final_complete_design' if len(scores) == 1620 else 'provisional_incomplete_design',
              'analysis_unit': 'graph; average repetitions within graph before paired resampling',
              'primary_estimand': 'Names minus Numeric reward, averaged across shared neutral A and B',
              'secondary_estimand': 'Identifier-sorted label gap minus shared-neutral label gap',
              'uncertainty': 'Unadjusted percentile intervals; only the pooled-neutral reward gap is designated primary',
              'scope': 'Two sampled neutral orders and the supplied label inventories; no universal order decomposition',
              'diagnostic_note': 'Candidate extraction is exploratory, arrow-delimited and separate from final answers.',
              'policies': {}}
    if common:
        rng = np.random.default_rng(config['bootstrap_seed'])
        draws = draws or config['bootstrap_draws']
        matrices = {p: np.array([[np.mean([scores[g, p, l, rep]['reward'] for rep in range(3)])
                                 for l in e.LABELS] for g in common]) for p in e.POLICIES}
        neutral = (matrices['neutral_A'] + matrices['neutral_B'])/2
        for p, matrix in list(matrices.items()) + [('pooled_neutral', neutral)]:
            report['policies'][p] = summarize(matrix, draws, rng)
        interaction = (matrices['identifier_sorted'][:, 1] - matrices['identifier_sorted'][:, 0]) - \
                      (neutral[:, 1] - neutral[:, 0])
        bs = interaction[rng.integers(len(common), size=(draws, len(common)))].mean(axis=1)
        report['policy_interaction'] = {'definition': 'sorted Names-Numeric gap minus pooled neutral Names-Numeric gap',
                  'estimate_pp': float(100*interaction.mean()), '95pct_ci_pp': (100*np.quantile(bs, [.025, .975])).tolist()}
    e.write_json(out / 'analysis.json', report)
    lines = [f"Status: {report['status']}", f"Completed responses: {len(scores)}/1620; common complete graphs: {len(common)}/90.",
             'Model outputs without a usable path are scored zero, including length-limited outputs.',
             'API/transport failures are reported separately; intended-attempt zero-imputation is a sensitivity only.',
             'An incomplete run is provisional; common complete graphs may be a selected subset.']
    if common:
        r = report['policies']['pooled_neutral']
        lines.append(f"Primary neutral label gap: {r['names_minus_numeric_pp']:.3f} pp; unadjusted 95% CI {r['gap_95pct_ci_pp']}.")
        lines.append('Reward-shortfall ratios are not failure-risk ratios. Intervals spanning 1 do not establish equivalence.')
    (out / 'SUMMARY.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=e.ROOT / 'plan')
    p.add_argument('--run', type=Path, default=e.ROOT / 'run')
    p.add_argument('--out', type=Path, default=e.ROOT / 'analysis')
    args = p.parse_args()
    analyze(args.plan, args.run, args.out)
