import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from analysis.adaptive_verify import verify_run
from examples.walkthrough import walkthrough
from handoff.io import assets, baseline_row, profile, read
from handoff.score import joined_prediction
from vlm_reasoning.agent_tools import Request


class HandoffTests(unittest.TestCase):
    def test_reference_settings(self):
        for model, frames in [('Qwen3.5-9B',96), ('Qwen3.6-27B',64)]:
            p = profile(model)
            self.assertEqual(p['budget']['unique'], frames)
            self.assertEqual(p['budget']['presentations'], 208)
            self.assertEqual(p['prompt_profile'], 'm5-temporal-grammar-v1')
            self.assertEqual((p['decoding'], p['thinking'], p['seed'], p['final_tokens']), ('greedy', False, 2026, 512))

    def test_walkthrough_and_offline_join(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / 'demo'
            pred = walkthrough(out)
            [request] = read(out/'requests.json')
            [check] = verify_run(out)
            self.assertEqual((pred['prediction'], pred['frame_indices'], check['calls']), ('00:00:13', [4,12], 6))
            self.assertEqual(check['stop'], 'voluntary_finish')
            self.assertGreater(pred['state']['presentations'], check['frames'])
            row = dict(id=request['question_id'], video=request['video'], question=request['question'],
                       track=request['track'], timestamp_start='00:00:10', timestamp_end='00:00:14', answer='00:00:13')
            self.assertEqual(joined_prediction(out, [row])['answer'], row['answer'])
            with self.assertRaises(ValueError):
                joined_prediction(out, [dict(row, timestamp_start='00:00:11')])
            with self.assertRaises(FileExistsError):
                walkthrough(out)
            with self.assertRaises(ValueError):
                Request.from_json(dict(request, answer=row['answer']))

    def test_paths_and_native_seconds(self):
        with TemporaryDirectory() as tmp:
            cfg = Path(tmp) / 'assets.json'
            cfg.write_text(json.dumps({'data':'data'}))
            self.assertEqual(assets(cfg)['data'], Path(tmp) / 'data')
        q = Request('example','example.avi','procedure','Which view?',3600.25,3661)
        row = baseline_row(q)
        self.assertEqual((row['timestamp_start'], row['timestamp_end']), ('01:00:00.25','01:01:01'))


if __name__ == '__main__':
    unittest.main()
