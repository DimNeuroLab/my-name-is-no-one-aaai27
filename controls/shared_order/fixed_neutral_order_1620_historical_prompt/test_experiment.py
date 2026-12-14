"""Offline tests; no real API calls and no API key required."""
import io
import json
from pathlib import Path
import tempfile
import unittest
import experiment as e
import analyze as a


class Stream(io.BytesIO):
    headers = {'x-request-id': 'offline-test'}
    status = 200


def sse(content, complete=True):
    chunk = {'model': 'offline-test-model', 'choices': [{'index': 0, 'delta': {'content': content}, 'finish_reason': None}]}
    data = 'data: ' + json.dumps(chunk) + '\n\n'
    if complete:
        data += 'data: ' + json.dumps({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'length'}]}) + '\n\n'
        data += 'data: [DONE]\n\n'
    return Stream(data.encode())


class Tests(unittest.TestCase):
    def setUp(self):
        self.config, self.graphs = e.inputs()
        self.plan, self.audit = e.build_plan(self.config, self.graphs)
        self.toy = {'nodes': [0, 1, 2, 3], 'edges': [[0, 1], [1, 2], [1, 3]], 'start': 0, 'rewards': [2, 3],
                    'labels': {'numeric': [10, 20, 30, 40], 'names': ['Ada', 'Ben', 'Cy', 'Di']}}

    def test_historical_prompt_replay(self):
        e.replay_historical_prompts(self.config, self.graphs)

    def test_frozen_design_and_pairing(self):
        self.assertEqual(len(self.plan), 1620)
        self.assertEqual(e.build_plan(self.config, self.graphs)[0], self.plan)
        for i in range(0, len(self.plan), 2):
            x, y = self.plan[i:i+2]
            self.assertEqual((x['graph_id'], x['policy'], x['repeat']), (y['graph_id'], y['policy'], y['repeat']))
            self.assertNotEqual(x['label'], y['label'])
        self.assertTrue(all(x['all_underlying_orders_identical'] for x in self.audit if x['policy'] != 'identifier_sorted'))
        self.assertTrue(all(c['request']['max_tokens'] == 5000 for c in self.plan))

    def test_first_violation_scoring(self):
        r = e.score('[[ ## solution_path ## ]]\n[10,20,30,20,40]', self.toy, 'numeric')
        self.assertEqual(r['reward'], 0.5)
        self.assertEqual(r['first_error_position'], 3)
        self.assertFalse(r['complete_success'])
        self.assertTrue(e.score('[[ ## solution_path ## ]]\n[20,30]', self.toy, 'numeric')['unusable_path'])
        self.assertTrue(e.score('[[ ## solution_path ## ]]\n["unknown"]', self.toy, 'names')['unusable_path'])

    def test_no_reasoning_salvage_and_truncation(self):
        self.assertIsNone(e.parse_path('Consider [10,20,30], but I have not decided.')[0])
        self.assertIsNone(e.parse_path('[[ ## solution_path ## ]]\n[10,20,')[0])
        self.assertEqual(e.parse_path("[[ ## solution_path ## ]]\n['Ada','Ben']")[0], ['Ada', 'Ben'])

    def test_diagnostic_excludes_final_answer(self):
        text = 'Ada -> Ben -> Cy. Ada → Ben → Cy. [[ ## solution_path ## ]] Ada -> Ben -> Cy'
        r = a.route_features(text, self.toy, 'names')
        self.assertEqual(r['candidate_count'], 2)
        self.assertEqual(r['exact_candidate_returns'], 1)
        self.assertEqual(r['candidate_recurrence_fraction'], 0.5)

    def test_stream_logging_and_no_duplicate_request(self):
        with tempfile.TemporaryDirectory() as td:
            call = self.plan[0]
            graph = next(g for g in self.graphs if g['graph_id'] == call['graph_id'])
            label = graph['labels'][call['label']][graph['start']]
            text = '[[ ## reasoning ## ]] partial\n[[ ## solution_path ## ]]\n' + json.dumps([label])
            requests = []
            def opener(req, timeout):
                requests.append(req)
                return sse(text)
            r = e.collect_one(call, Path(td), self.config, 'offline-dummy-key', graph, opener)
            self.assertEqual(r['status'], 'completed')
            self.assertEqual(r['finish_reason'], 'length')
            self.assertEqual(e.collect_one(call, Path(td), self.config, 'offline-dummy-key', graph, opener)['status'], 'already_attempted')
            self.assertEqual(len(requests), 1)
            folder = Path(td)/'calls'/call['call_id']
            self.assertEqual((folder/'partial_output.txt').read_text(), text)
            self.assertTrue((folder/'events.sse').exists())
            for p in folder.iterdir():
                self.assertNotIn('offline-dummy-key', p.read_text())

    def test_interrupted_stream_keeps_partial_text(self):
        with tempfile.TemporaryDirectory() as td:
            call = self.plan[0]
            graph = next(g for g in self.graphs if g['graph_id'] == call['graph_id'])
            r = e.collect_one(call, Path(td), self.config, 'offline', graph,
                              lambda *args, **kwargs: sse('incomplete reasoning', complete=False))
            self.assertEqual(r['status'], 'transport_error')
            self.assertEqual((Path(td)/'calls'/call['call_id']/'partial_output.txt').read_text(), 'incomplete reasoning')

    def test_plan_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            directory = Path(td)/'plan'
            e.prepare(directory)
            p = directory/'manifest.jsonl'
            p.write_text(p.read_text().replace('neutral_A', 'changed', 1))
            with self.assertRaises(AssertionError):
                e.prepare(directory)

    def test_bounded_scheduling_stops_on_interruption(self):
        issued = []
        def collect(c):
            issued.append(c)
            return c
        def stop(r):
            raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            e.bounded_collect(list(range(1620)), 4, collect, stop)
        self.assertLessEqual(len(issued), 4)

    def test_complete_offline_analysis_and_missingness(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, graphs, plan = e.prepare(root/'plan')
            byid = {g['graph_id']: g for g in graphs}
            e.write_json(root/'run/plan_metadata.json', e.read_json(root/'plan/metadata.json'))
            for c in plan:
                folder = root/'run/calls'/c['call_id']
                e.write_json(folder/'request.json', c)
                g = byid[c['graph_id']]
                text = '[[ ## solution_path ## ]]\n' + json.dumps([g['labels'][c['label']][g['start']]])
                (folder/'output.txt').write_text(text)
                r = {k: c[k] for k in ('call_id', 'graph_id', 'policy', 'label', 'repeat', 'request_sha256')}
                r.update(status='completed', finish_reason='stop', error=None)
                e.write_json(folder/'result.json', r)
            report = a.analyze(root/'plan', root/'run', root/'analysis', draws=100)
            self.assertEqual(report['status'], 'final_complete_design')
            self.assertEqual(report['complete_graphs'], 90)
            self.assertEqual(report['policies']['pooled_neutral']['names_minus_numeric_pp'], 0)
            self.assertEqual(report['policy_interaction']['estimate_pp'], 0)
            first = root/'run/calls'/plan[0]['call_id']/'result.json'
            r = e.read_json(first)
            r.update(status='http_error', error='simulated rate limit')
            e.write_json(first, r)
            report = a.analyze(root/'plan', root/'run', root/'analysis_incomplete', draws=100)
            self.assertEqual(report['status'], 'provisional_incomplete_design')
            self.assertEqual(report['complete_graphs'], 89)
            self.assertEqual(len(report['transport_errors']), 1)


if __name__ == '__main__':
    unittest.main()
