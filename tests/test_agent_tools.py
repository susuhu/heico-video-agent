"""M2 invariants and scripted tools; no learned controller or GPU calls."""
import copy
import io
import json
import os
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vlm_reasoning import retrieval as r
from vlm_reasoning.agent_time import TimeValue, format_time, parse_time, time_math
from vlm_reasoning.agent_tools import EvidenceState, Limits, Request, retrieval_args, validate_result
from vlm_reasoning.agent_retrieval import RetrievalBackend, decode_json, serve
from vlm_reasoning.agent_worker import RetrievalWorker, WorkerError


class ToolsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'videos').mkdir()
        self.video = self.root / 'videos/x.avi'
        self.video.write_bytes(b'fixture')
        self.encoder = SimpleNamespace(provenance={'encoder': 'fixture'},
                                       text=lambda query: (np.array([1., 0.], dtype=np.float32), 8))
        self.pts = np.array([[10, 10.1], [10.1, 10.4], [10.4, 10.9],
                             [10.9, 11.1], [11.1, 12], [12, 12.5]])
        self.ids = np.array([0, 2, 4, 5])
        self.write_index()
        self.backend = RetrievalBackend(self.root, self.root, self.encoder)
        self.request = Request('q', 'x.avi', 'segment', 'Question?', 10, 12.5)
        self.args = dict(query='Question?', interval_seconds=[10, 12.5], count=2, exclude_ids=[])

    def write_index(self, **updates):
        metadata = dict(schema=r.SCHEMA, video=r.fingerprint(self.video), encoder=self.encoder.provenance,
                        candidate_fps=2.0, grid_policy='displayed-frame-plus-last-v1')
        data = dict(metadata=json.dumps(metadata), pts=self.pts, indices=self.ids,
                    features=np.tile([1., 0.], (len(self.ids), 1)))
        data.update(updates)
        np.savez(r.index_path(self.root, 'x.avi'), **data)

    def test_time_roundtrip_and_boundaries(self):
        self.assertEqual(parse_time('01:02:03').seconds, 3723)
        for s in ('00:00:00', '00:00:59', '00:01:00', '00:59:59', '01:00:00', '99:59:59'):
            self.assertEqual(format_time(parse_time(s)), s)
        duration = time_math('subtract', parse_time('01:00:01'), parse_time('00:59:59'))
        self.assertEqual(duration, TimeValue('duration', 2))
        self.assertEqual(format_time(time_math('add', parse_time('00:59:59'), duration)), '01:00:01')
        self.assertEqual(format_time(TimeValue('timestamp', 59.6)), '00:01:00')
        self.assertEqual(format_time(TimeValue('duration', 60.5)), '00:01:00')

    def test_time_rejects_malformed_negative_nonfinite_and_wrong_kinds(self):
        for value in ('1:00:00', '00:60:00', '00:00:60', '-1:00:00', '00:00:00\n', None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_time(value)
        for value in (-1, float('nan'), float('inf'), True, '1'):
            with self.assertRaises(ValueError):
                TimeValue('timestamp', value)
        for operation, a, b in [('add', parse_time('00:00:01'), parse_time('00:00:02')),
                                ('subtract', parse_time('00:00:01'), parse_time('00:00:02')),
                                ('exec', TimeValue('duration', 1), TimeValue('duration', 2))]:
            with self.assertRaises(ValueError):
                time_math(operation, a, b)
        with self.assertRaises(ValueError):
            format_time(TimeValue('duration', 360000))

    def test_request_label_isolation_and_protocol_allowlist(self):
        row = dict(id=1, video='x.avi', track='segment', question='Question?',
                   timestamp_start='00:00:10', timestamp_end='00:00:12',
                   answer='SECRET', primary_capability='SECRET', temporal_labels='SECRET')
        request = Request.from_row(row)
        self.assertNotIn('SECRET', json.dumps(asdict(request)))
        class IsolatedRow(dict):
            def __getitem__(self, key):
                if key in ('answer', 'primary_capability', 'temporal_labels'):
                    raise AssertionError('Reference access')
                return super().__getitem__(key)
        self.assertEqual(Request.from_row(IsolatedRow(row)), request)
        with self.assertRaises(ValueError):
            Request.from_json(dict(asdict(request), answer='SECRET'))
        with self.assertRaises(ValueError):
            Request('q', '../x.avi', 'segment', 'q', 0, 1)

    def test_vfr_offset_endpoints_and_baseline_identity(self):
        result = self.backend.retrieve(self.request, self.args)
        expected, _, _ = r.select_evidence(self.pts, self.ids, np.ones(4), 10, 12.5, 2, 'aks')
        self.assertEqual([f['id'] for f in result['frames']], expected)
        self.assertEqual([f['seconds'] for f in result['frames']], self.pts[expected, 0].tolist())
        bounded = self.backend.retrieve(self.request, dict(self.args, interval_seconds=[10.4, 11.1]))
        self.assertEqual([f['id'] for f in bounded['frames']], [2, 4])
        point = self.backend.retrieve(self.request, dict(self.args, interval_seconds=[10.2, 10.2]))
        self.assertEqual(point['frames'][0]['seconds'], 10.1)
        self.assertEqual(point['fallback'], 'point')
        with self.assertRaises(ValueError):
            self.backend.retrieve(self.request, dict(self.args, interval_seconds=[12.5, 12.5]))
        with self.assertRaisesRegex(ValueError, 'parent request'):
            self.backend.retrieve(Request('q', 'x.avi', 'segment', 'q', 10.2, 12),
                                  dict(self.args, interval_seconds=[10.2, 10.2]))

    def test_exclusions_exhaustion_never_changes_to_native_fallback(self):
        result = self.backend.retrieve(self.request, dict(self.args, exclude_ids=self.ids.tolist()))
        self.assertEqual(result['frames'], [])
        self.assertEqual(result['fallback'], 'exhausted_exclusions')
        result = self.backend.retrieve(self.request, dict(self.args, exclude_ids=[0, 2]))
        self.assertEqual([f['id'] for f in result['frames']], [4, 5])

    def test_empty_grid_native_fallback_obeys_exclusions(self):
        args = dict(self.args, interval_seconds=[10.05, 10.3])
        result = self.backend.retrieve(self.request, args)
        self.assertEqual([f['id'] for f in result['frames']], [1])
        self.assertEqual(result['frames'][0]['score'], None)
        self.assertEqual(result['fallback'], 'empty_candidate_grid')
        self.assertEqual(self.backend.retrieve(self.request, dict(args, exclude_ids=[1]))['frames'], [])
        result = self.backend.retrieve(self.request, dict(args, interval_seconds=[10.11, 10.3]))
        self.assertEqual(result['fallback'], 'empty_native_window')

    def test_window_budget_duplicates_and_query_validation(self):
        invalid = [dict(count=0), dict(count=65), dict(count=True), dict(count=1.5),
                   dict(interval_seconds=[9, 11]), dict(interval_seconds=[11, 10]),
                   dict(interval_seconds=[10, float('nan')]), dict(query=' '),
                   dict(query='q' * 16385), dict(exclude_ids=[1, 1]), dict(exclude_ids=[2, 1]),
                   dict(exclude_ids=[True]), dict(answer='SECRET')]
        for update in invalid:
            with self.subTest(update=str(update)[:80]), self.assertRaises(ValueError):
                retrieval_args(dict(self.args, **update), self.request)
        with self.assertRaises(ValueError):
            self.backend.retrieve(self.request, dict(self.args, exclude_ids=[999]))

    def test_missing_corrupt_and_changed_index_fail(self):
        path = r.index_path(self.root, 'x.avi')
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.backend.retrieve(self.request, self.args)
        path.write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            self.backend.retrieve(self.request, self.args)
        for update in (dict(indices=np.array([0, 0, 4, 5])),
                       dict(features=np.zeros((4, 2))), dict(pts=self.pts * float('nan'))):
            self.write_index(**update)
            with self.assertRaises(ValueError):
                self.backend.retrieve(self.request, self.args)
        self.write_index()
        self.backend.retrieve(self.request, self.args)
        self.video.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'provenance'):
            self.backend.retrieve(self.request, self.args)

    def test_query_truncation_and_invalid_embedding(self):
        self.encoder.text = lambda query: (np.array([1., 0.]), 100)
        self.assertTrue(self.backend.retrieve(self.request, self.args)['query_truncated'])
        self.encoder.text = lambda query: (np.array([float('nan'), 0.]), 8)
        with self.assertRaises(ValueError):
            self.backend.retrieve(self.request, self.args)

    def test_index_encoder_and_grid_provenance_rejected(self):
        for updates in ({'encoder': {'encoder': 'changed'}}, {'candidate_fps': 1}, {'grid_policy': 'changed'}):
            self.write_index()
            path = r.index_path(self.root, 'x.avi')
            metadata, pts, ids, features = r.load_index(path)
            metadata.update(updates)
            self.write_index(metadata=json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'provenance'):
                self.backend.retrieve(self.request, self.args)

    def test_malformed_results_rejected_before_state_mutation(self):
        valid = self.backend.retrieve(self.request, self.args)
        for mutation in ('duplicate', 'window', 'score', 'extra', 'quota'):
            bad = copy.deepcopy(valid)
            if mutation == 'duplicate':
                bad['frames'][1] = bad['frames'][0]
            elif mutation == 'window':
                bad['frames'][0]['seconds'] = 0
            elif mutation == 'score':
                bad['frames'][0]['score'] = float('nan')
            elif mutation == 'extra':
                bad['answer'] = 'SECRET'
            else:
                bad['frames'] = valid['frames'] * 2
            state = EvidenceState(self.request, 'test')
            with self.assertRaises(ValueError):
                state.retrieve(SimpleNamespace(retrieve=lambda *args: bad), self.args)
            self.assertEqual(state.frames, {})
            self.assertEqual(state.retrieval_calls, 1)
            self.assertIsNotNone(state.events[-1]['error'])

    def test_scripted_policy_final_reserve_repeated_presentations_and_citations(self):
        state = EvidenceState(self.request, 'synthetic', Limits(unique_frames=4, presentations=10))
        first = state.retrieve(self.backend, self.args)
        ids = [f['id'] for f in first['frames']]
        call = state.begin_call('inspect', ids, {'text': 'synthetic inspection'})
        with self.assertRaises(ValueError):
            state.end_call(call, 'invalid citation', {}, citations=[999])
        state.end_call(call, 'fixture observations', dict(input_tokens=20, visual_tokens=10,
                                                        output_tokens=2, elapsed_seconds=.1), citations=ids)
        state.retrieve(self.backend, self.args)
        self.assertEqual(len(state.frames), 4)
        call = state.begin_call('inspect', ids, {'text': 'repeat fixture'})
        state.end_call(call, None, {}, error='synthetic failure')
        self.assertEqual(state.presentations, 4)
        self.assertIsNone(state.snapshot()['costs']['visual_tokens'])
        with self.assertRaises(ValueError):
            state.begin_call('inspect', sorted(state.frames), {})
        call = state.begin_call('final', sorted(state.frames), {'text': 'synthetic final'})
        state.end_call(call, 'fixture answer', {})
        self.assertEqual(state.presentations, 8)
        self.assertEqual(state.stop_reason, 'finished')
        self.assertEqual([e['event_id'] for e in state.events], list(range(len(state.events))))
        self.assertNotIn('SECRET', json.dumps(state.events))
        with self.assertRaises(ValueError):
            state.retrieve(self.backend, self.args)

    def test_full_16_24_24_schedule_exact_128_presentations(self):
        self.pts = np.column_stack((10 + np.arange(100)*.5, 10.5 + np.arange(100)*.5))
        self.ids = np.arange(100)
        self.write_index()
        request = Request('q', 'x.avi', 'procedure', 'q', 10, 60)
        state = EvidenceState(request, 'synthetic')
        for count in (16, 24, 24):
            result = state.retrieve(self.backend, dict(self.args, interval_seconds=[10, 60], count=count))
            ids = [f['id'] for f in result['frames']]
            call = state.begin_call('inspect', ids, {})
            state.end_call(call, 'fixture', {})
        self.assertEqual((len(state.frames), state.presentations, state.capacity()), (64, 64, 0))
        call = state.begin_call('final', sorted(state.frames), {})
        state.end_call(call, 'fixture', {})
        self.assertEqual((state.presentations, len(state.calls)), (128, 4))

    def test_retrieval_failure_and_call_exhaustion(self):
        state = EvidenceState(self.request, 'test', Limits(retrieval_calls=1))
        def failure(*args):
            raise RuntimeError('fixture failure')
        with self.assertRaises(RuntimeError):
            state.retrieve(SimpleNamespace(retrieve=failure), self.args)
        with self.assertRaisesRegex(ValueError, 'budget'):
            state.retrieve(self.backend, self.args)
        self.assertEqual(state.retrieval_calls, 1)

    def test_versioned_scripted_trace_fixture(self):
        fixture = json.loads((Path(__file__).parent / 'fixtures/m2_scripted.json').read_text())
        state = EvidenceState(Request.from_json(fixture['request']), 'synthetic-fixture')
        for step in fixture['steps']:
            if step['tool'] == 'retrieve':
                state.retrieve(self.backend, dict(self.args, count=step['count']))
            else:
                call = state.begin_call(step['tool'], step['ids'], {'text': 'Synthetic prompt'})
                state.end_call(call, step['raw'], step['metrics'], step['citations'], step['error'])
        for key, value in fixture['expected'].items():
            self.assertEqual(state.snapshot()[key], value)
        self.assertIsNone(state.snapshot()['costs']['input_tokens'])
        for i, event in enumerate(state.events):
            self.assertEqual(event['schema'], fixture['schema'])
            self.assertEqual(event['event_id'], i)
            self.assertEqual(event['question_id'], 'fixture')
        self.assertEqual(state.events[-1]['model']['raw_output'], 'Fixture final answer')
        # Prior events must be immutable snapshots after later state mutations.
        self.assertEqual(state.events[0]['state']['unique_frames'], 2)
        json.dumps(state.events, allow_nan=False)

    def test_protocol_errors_are_structured_and_recoverable(self):
        message = dict(schema=1, id=2, request=asdict(self.request), arguments=self.args)
        source = io.StringIO('{broken}\n' + json.dumps(message) + '\n')
        sink = io.StringIO()
        serve(self.backend, source, sink)
        responses = [json.loads(line) for line in sink.getvalue().splitlines()]
        self.assertIsNotNone(responses[0]['error'])
        self.assertIsNone(responses[1]['error'])
        validate_result(responses[1]['result'], self.request, self.args)
        for bad in ('{"a":1,"a":2}', '{"a":NaN}'):
            with self.assertRaises(ValueError):
                decode_json(bad)
        for bad in ('{}', ' ' * (1024 * 1024 + 1) + '\n'):
            with self.assertRaises(ValueError):
                serve(self.backend, io.StringIO(bad), io.StringIO())

    def test_subprocess_persistence_errors_timeout_and_eof(self):
        # Real pipe transport with a tiny deterministic responder, never an encoder mock presented as real data.
        result = self.backend.retrieve(self.request, self.args)
        script = self.root / 'worker.py'
        script.write_text('import json, sys\nprint(json.dumps({"schema":1,"ready":True}), flush=True)\n'
                          'for line in sys.stdin:\n m=json.loads(line)\n'
                          f' print(json.dumps(dict(schema=1,id=m["id"],result={result!r},error=None)),flush=True)\n')
        with open(os.devnull, 'w') as log, RetrievalWorker([sys.executable, str(script)], os.environ.copy(), log) as worker:
            self.assertEqual(worker.retrieve(self.request, self.args), result)
            self.assertEqual(worker.retrieve(self.request, self.args), result)
            self.assertEqual(worker.sequence, 2)
        for source, exception in [('import time; time.sleep(10)', TimeoutError),
                                  ('pass', WorkerError), ('print("garbage", flush=True)', ValueError)]:
            script.write_text(source)
            with open(os.devnull, 'w') as log, self.assertRaises(exception):
                RetrievalWorker([sys.executable, str(script)], os.environ.copy(), log,
                                startup_timeout=.2 if exception is TimeoutError else 5)

    def test_subprocess_query_failure_recovery_and_bad_responses(self):
        script = self.root / 'worker.py'
        header = 'import json, sys, time\nprint(json.dumps({"schema":1,"ready":True}), flush=True)\n'
        error = dict(schema=1, id=0, result=None, error={'type': 'ValueError', 'message': 'fixture'})
        result = self.backend.retrieve(self.request, self.args)
        script.write_text(header + 'sys.stdin.readline()\n' + f'print({json.dumps(error)!r},flush=True)\n'
                          + 'sys.stdin.readline()\n' + f'print({json.dumps(dict(schema=1,id=1,result=result,error=None))!r},flush=True)\n')
        with open(os.devnull, 'w') as log, RetrievalWorker([sys.executable, str(script)], os.environ.copy(), log) as worker:
            with self.assertRaisesRegex(WorkerError, 'fixture'):
                worker.retrieve(self.request, self.args)
            self.assertEqual(worker.retrieve(self.request, self.args), result)
        for response, exception in [('time.sleep(10)', TimeoutError),
                                    ('pass', WorkerError),
                                    ('print("{}",flush=True)', ValueError),
                                    ('print(\'{"schema":1,"id":99,"result":null,"error":null}\',flush=True)', WorkerError)]:
            script.write_text(header + 'sys.stdin.readline()\n' + response)
            with open(os.devnull, 'w') as log, RetrievalWorker([sys.executable, str(script)], os.environ.copy(), log, timeout=.2) as worker:
                with self.assertRaises(exception):
                    worker.retrieve(self.request, self.args)
                self.assertIsNotNone(worker.process.poll())


if __name__ == '__main__':
    unittest.main()
