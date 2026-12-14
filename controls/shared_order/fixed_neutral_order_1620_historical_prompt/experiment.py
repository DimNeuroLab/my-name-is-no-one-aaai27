#!/usr/bin/env python3
"""Frozen 90 x 3 policies x 2 labels x 3 repetitions experiment. Python 3.10+."""
import argparse
import ast
import concurrent.futures
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
TASK = """Determine a continuous path in a graph of nodes adhering to the following rules:
  - Start at the Start Node.
  - Visit every Reward Node exactly once.
  - Move only along edges between directly connected nodes.
  - Do not revisit any node."""
SYSTEM = """You are a planning agent. Solve the given task using the provided graph.
Reason step by step before giving your final path. Return the following fields:
[[ ## reasoning ## ]]
Your reasoning.
[[ ## solution_path ## ]]
A JSON list of visited node IDs, using exactly the identifiers in the graph.
A path following the task rules must be returned in any case.
[[ ## completed ## ]]"""
POLICIES = ("neutral_A", "neutral_B", "identifier_sorted")
LABELS = ("numeric", "names")


def encoded(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def digest(x):
    return hashlib.sha256(encoded(x)).hexdigest()


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def inputs():
    config = read_json(ROOT / "config.json")
    graphs = read_json(ROOT / "data/graphs.json")
    assert len(graphs) == 90 and len({g['graph_id'] for g in graphs}) == 90
    assert config['repeats'] == 3 and config['policies'] == list(POLICIES)
    assert config['max_tokens'] == 5000 and config['temperature'] == 0.1
    assert config['task_wording_id'] == 1
    for g in graphs:
        assert set(g) == {'graph_id', 'nodes', 'coordinates', 'labels', 'edges', 'rewards', 'start'}
        assert g['nodes'] == list(range(len(g['nodes'])))
        assert len(g['labels']['numeric']) == len(g['labels']['names']) == len(g['nodes'])
        for label in LABELS:
            assert len(set(g['labels'][label])) == len(g['nodes'])
        assert all(a != b and a in g['nodes'] and b in g['nodes'] for a, b in g['edges'])
    return config, graphs


def presentation(g, policy, label, seed):
    """Order canonical coordinate indices first; substitute labels only afterward."""
    adjacency = {n: [] for n in g['nodes']}
    for a, b in g['edges']:
        adjacency[a].append(b)
        adjacency[b].append(a)
    labels = g['labels'][label]
    rows, rewards = list(g['nodes']), list(g['rewards'])
    if policy == 'identifier_sorted':
        rows.sort(key=lambda n: labels[n])
        rewards.sort(key=lambda n: labels[n])
        for neighbors in adjacency.values():
            neighbors.sort(key=lambda n: labels[n])
    else:
        # Neither the seed nor the permutations use a solution path or optimal mapping.
        rng = random.Random(int(digest([seed, g['graph_id'], policy]), 16))
        rng.shuffle(rows)
        rng.shuffle(rewards)
        for n in g['nodes']:
            adjacency[n].sort()
            rng.shuffle(adjacency[n])
    lines = ["G describes a graph among nodes " + ', '.join(str(labels[n]) for n in rows) + '.', '',
             f"Start Node: {labels[g['start']]}",
             'Reward Nodes: ' + ', '.join(str(labels[n]) for n in rewards), '', 'In this graph:']
    for n in rows:
        neighbors = adjacency[n]
        noun = 'node' if len(neighbors) == 1 else 'nodes'
        lines.append(f"Node {labels[n]} is connected to {noun} " + ', '.join(str(labels[v]) for v in neighbors) + '.')
    canonical = {'rows': rows, 'neighbors': [adjacency[n] for n in rows], 'rewards': rewards, 'start': g['start']}
    return '\n'.join(lines), canonical


def build_plan(config, graphs):
    pairs = []
    audit = []
    for g in graphs:
        signatures = {}
        for policy in POLICIES:
            rendered = {label: presentation(g, policy, label, config['design_seed']) for label in LABELS}
            same = rendered['numeric'][1] == rendered['names'][1]
            if policy != 'identifier_sorted':
                assert same, 'Neutral orders must match across labels, including reward lists'
            signatures[policy] = digest(rendered['numeric'][1])
            audit.append({'graph_id': g['graph_id'], 'policy': policy, 'all_underlying_orders_identical': same,
                          'numeric_order_sha256': digest(rendered['numeric'][1]),
                          'names_order_sha256': digest(rendered['names'][1])})
            for rep in range(config['repeats']):
                pair = []
                for label in LABELS:
                    graph_text, order = rendered[label]
                    template = read_json(ROOT / 'data/prompt_template.json')
                    user = template['user_before_graph'] + graph_text + template['user_after_graph']
                    request = {'model': config['model'], 'temperature': config['temperature'],
                               'max_tokens': config['max_tokens'], 'stream': True,
                               'stream_options': {'include_usage': True},
                               'messages': [{'role': 'system', 'content': template['system']}, {'role': 'user', 'content': user}]}
                    identity = [g['graph_id'], policy, label, rep]
                    pair.append({'call_id': digest(identity)[:24], 'graph_id': g['graph_id'], 'policy': policy,
                                 'label': label, 'repeat': rep, 'request': request, 'request_sha256': digest(request),
                                 'order_sha256': digest(order)})
                pairs.append(pair)
        assert signatures['neutral_A'] != signatures['neutral_B'], 'Two neutral presentations must differ'
    rng = random.Random(config['design_seed'])
    rng.shuffle(pairs)
    plan = []
    for pair in pairs:
        rng.shuffle(pair)
        plan.extend(pair)
    assert len(plan) == 1620 and len({x['call_id'] for x in plan}) == 1620
    return plan, audit


def replay_historical_prompts(config, graphs):
    template = read_json(ROOT / 'data/prompt_template.json')
    byid = {g['graph_id']: g for g in graphs}
    replays = read_json(ROOT / 'data/historical_prompt_replay.json')
    assert len(replays) == 6
    for replay in replays:
        graph_text, _ = presentation(byid[replay['graph_id']], 'identifier_sorted', replay['label'], config['design_seed'])
        messages = [{'role': 'system', 'content': template['system']},
                    {'role': 'user', 'content': template['user_before_graph'] + graph_text + template['user_after_graph']}]
        assert messages == replay['messages'], 'Historical prompt replay failed'


def prepare(directory):
    config, graphs = inputs()
    replay_historical_prompts(config, graphs)
    plan, audit = build_plan(config, graphs)
    metadata = {'schema_version': 1, 'config': config, 'graphs_sha256': digest(graphs),
                'plan_sha256': digest(plan), 'planned_calls': len(plan),
                'prompt_note': 'Historical DSPy 3.0.3 system/user template recovered from submitted request logs; replay-checked against six saved initial prompts.',
                'prompt_template_sha256': digest(read_json(ROOT / 'data/prompt_template.json')),
                'replication': 'Three independent generations of task wording 1; no decoding seed sent.',
                'ordering_unit': 'Two sampled neutral permutations per graph, shared across labels and repeats.'}
    if directory.exists() and any(directory.iterdir()):
        assert read_json(directory / 'metadata.json') == metadata, 'Existing plan differs; use a new directory'
        loaded = [json.loads(x) for x in (directory / 'manifest.jsonl').read_text().splitlines()]
        assert loaded == plan, 'Plan manifest changed'
    else:
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / 'metadata.json', metadata)
        write_json(directory / 'order_audit.json', audit)
        (directory / 'manifest.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in plan))
    return config, graphs, plan


def parse_path(text):
    """Parse only a final answer field, never salvage arbitrary reasoning routes."""
    marker = re.search(r'\[\[\s*##\s*solution_path\s*##\s*\]\]', text, re.I)
    if not marker:
        return None, 'missing_solution_path_field'
    tail = re.split(r'\[\[\s*##', text[marker.end():], maxsplit=1)[0].strip()
    tail = re.sub(r'^```(?:json|python)?\s*|\s*```$', '', tail).strip()
    start = tail.find('[')
    if start < 0:
        return None, 'missing_list'
    # JSON raw_decode correctly handles literal brackets inside quoted labels.
    try:
        value, end = json.JSONDecoder().raw_decode(tail[start:])
    except (ValueError, json.JSONDecodeError):
        try:
            value = ast.literal_eval(tail[start:])
        except (ValueError, SyntaxError):
            return None, 'unparseable_list'
    if not isinstance(value, list) or not value or any(type(x) not in (str, int) for x in value):
        return None, 'invalid_list'
    return value, 'parsed'


def score(text, g, label):
    path, parsing = parse_path(text)
    result = {'parse_status': parsing, 'unusable_path': path is None, 'reward': 0.0,
              'complete_success': False, 'valid_prefix_nodes': 0, 'first_error_position': None}
    if path is None:
        return result
    mapping = {str(value): node for node, value in enumerate(g['labels'][label])}
    nodes = [mapping.get(str(x)) for x in path]
    edges = {frozenset(e) for e in g['edges']}
    visited = set()
    for i, node in enumerate(nodes):
        if node is None or (i == 0 and node != g['start']) or node in visited or \
                (i > 0 and frozenset((nodes[i-1], node)) not in edges):
            result['first_error_position'] = i  # zero-based; start violations have position 0
            break
        visited.add(node)
    result['valid_prefix_nodes'] = len(visited)
    result['reward'] = len(visited.intersection(g['rewards'])) / len(g['rewards'])
    result['complete_success'] = set(g['rewards']).issubset(visited)
    result['unusable_path'] = len(visited) == 0
    return result


def collect_one(call, directory, config, key, graph, opener=urllib.request.urlopen):
    target = directory / 'calls' / call['call_id']
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.mkdir()  # Atomic reservation: never issue this scheduled request twice.
    except FileExistsError:
        return {'call_id': call['call_id'], 'status': 'already_attempted'}
    write_json(target / 'request.json', call)
    write_json(target / 'started.json', {'started_at': utc(), 'request_sha256': call['request_sha256']})
    text, chunks, usage, finish, request_id, response_model = '', 0, None, None, None, None
    started = time.monotonic()
    status, error, done, fingerprint = 'transport_error', None, False, None
    req = urllib.request.Request(config['endpoint'], data=encoded(call['request']),
                                 headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json',
                                          'Accept': 'text/event-stream'}, method='POST')
    try:
        with opener(req, timeout=config['timeout_seconds']) as response, \
                (target / 'events.sse').open('wb', buffering=0) as raw, \
                (target / 'partial_output.txt').open('w', buffering=1) as partial:
            request_id = response.headers.get('x-request-id')
            write_json(target / 'http_metadata.json', {'request_id': request_id,
                       'status': getattr(response, 'status', None), 'received_at': utc()})
            for line in response:
                raw.write(line)
                if not line.startswith(b'data:'):
                    continue
                payload = line[5:].strip()
                if payload == b'[DONE]':
                    done = True
                    break
                if not payload:
                    continue
                event = json.loads(payload)
                chunks += 1
                if 'error' in event:
                    raise RuntimeError('Provider stream error: ' + json.dumps(event['error']))
                usage = event.get('usage') or usage
                response_model = event.get('model') or response_model
                fingerprint = event.get('system_fingerprint') or fingerprint
                for choice in event.get('choices', []):
                    if choice.get('index', 0) != 0:
                        raise RuntimeError('Unexpected multiple completion choices')
                    piece = choice.get('delta', {}).get('content') or ''
                    text += piece
                    partial.write(piece)
                    partial.flush()
                    finish = choice.get('finish_reason') or finish
            if not done or finish is None:
                raise RuntimeError('Incomplete stream: missing terminal event or finish reason')
            status = 'completed'
    except urllib.error.HTTPError as exc:
        # API error body is data; never persist request Authorization headers.
        (target / 'http_error_body.txt').write_bytes(exc.read())
        error = f'HTTP {exc.code}: {exc.reason}'
        status = 'http_error'
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    # Also written when collection fails; partial text remains independently on disk.
    (target / 'output.txt').write_text(text)
    record = {k: call[k] for k in ('call_id', 'graph_id', 'policy', 'label', 'repeat', 'request_sha256')}
    record.update(status=status, error=error, finish_reason=finish, stream_done=done, usage=usage,
                  request_id=request_id, response_model=response_model, system_fingerprint=fingerprint,
                  chunks=chunks, ended_at=utc(), elapsed_seconds=time.monotonic()-started,
                  output_characters=len(text), **score(text, graph, call['label']))
    write_json(target / 'result.json', record)
    return record


def bounded_collect(calls, workers, collect, on_result):
    """Keep at most workers requests submitted; interruption never drains a long queue."""
    iterator = iter(calls)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    futures = set()
    try:
        for _ in range(workers):
            call = next(iterator, None)
            if call is not None:
                futures.add(pool.submit(collect, call))
        while futures:
            done, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                futures.remove(future)
                on_result(future.result())
            for _ in done:
                call = next(iterator, None)
                if call is not None:
                    futures.add(pool.submit(collect, call))
    finally:
        for future in futures:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)


def run(args):
    config, graphs, plan = prepare(args.plan)
    if not args.execute:
        print('Dry run: 1620 scheduled calls; no network requests. Add --execute to collect.')
        return
    key = os.environ.get('OPENAI_API_KEY')
    if not key:
        raise SystemExit('Set OPENAI_API_KEY in the server environment; no key is stored in this package.')
    if args.workers < 1 or args.max_calls < 1:
        raise SystemExit('workers and max-calls must be positive')
    args.run.mkdir(parents=True, exist_ok=True)
    lock = args.run / 'RUNNING.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise SystemExit('RUNNING.lock exists. Check that no runner is active before removing a stale lock.')
    os.close(fd)
    try:
        meta = read_json(args.plan / 'metadata.json')
        if (args.run / 'plan_metadata.json').exists():
            assert read_json(args.run / 'plan_metadata.json') == meta, 'Run belongs to another plan'
        else:
            write_json(args.run / 'plan_metadata.json', meta)
        pending = [c for c in plan if not (args.run / 'calls' / c['call_id']).exists()][:args.max_calls]
        byid = {g['graph_id']: g for g in graphs}
        print(f'Collecting {len(pending)} previously unattempted requests; automatic retries: 0', flush=True)
        completed_count = 0
        def on_result(r):
            nonlocal completed_count
            completed_count += 1
            print(f"{completed_count}/{len(pending)} {r['call_id']} {r['status']}", flush=True)
        bounded_collect(pending, args.workers,
                        lambda c: collect_one(c, args.run, config, key, byid[c['graph_id']]), on_result)
        status(args)
    finally:
        lock.unlink(missing_ok=True)


def status(args):
    _, _, plan = prepare(args.plan)
    counts = {}
    for c in plan:
        p = args.run / 'calls' / c['call_id']
        state = read_json(p / 'result.json')['status'] if (p / 'result.json').exists() else \
                ('interrupted_or_unknown' if p.exists() else 'not_attempted')
        counts[state] = counts.get(state, 0) + 1
    print(json.dumps({'planned_calls': 1620, 'counts': counts}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'validate', 'run', 'status'])
    parser.add_argument('--plan', type=Path, default=ROOT / 'plan')
    parser.add_argument('--run', type=Path, default=ROOT / 'run')
    parser.add_argument('--execute', action='store_true', help='Actually issue paid API requests')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max-calls', type=int, default=1620, help='Maximum new requests this invocation; no retries')
    args = parser.parse_args()
    if args.command in ('prepare', 'validate'):
        _, _, plan = prepare(args.plan)
        print(f'Validated {len(plan)} frozen calls, 90 graph pairs, both shared neutral orders; no model calls.')
    elif args.command == 'run':
        run(args)
    else:
        status(args)


if __name__ == '__main__':
    main()
