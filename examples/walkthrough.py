"""Run an actual M5 controller on a synthetic timeline with scripted model replies."""
import argparse
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from handoff.io import profile, save
from handoff.run import trajectory
from vlm_reasoning import heico
from vlm_reasoning.adaptive_tools import AdaptiveBackend
from vlm_reasoning.agent_time import seconds_number
from vlm_reasoning.agent_tools import Request
from vlm_reasoning.provisional_qa import ProvisionalPrompt
import json


class Timeline(AdaptiveBackend):
    def load(self, video):
        starts = np.arange(10., 15., 0.25)
        pts = np.column_stack([starts, starts + 0.25])
        ids = np.arange(0, len(pts), 2)
        return pts, ids, np.tile([1., 0.], (len(ids), 1)), dict(
            video={'path': video}, index_path='synthetic', index_sha256='0'*64, encoder={},
            candidate_fps=2.0, grid_policy='displayed-frame-plus-last-v1', policy='aks-balanced-v1')


class ScriptedModel:
    def __init__(self):
        self.replies = iter([
            dict(evidence_needed='Locate the marker.', actions=[dict(tool='point', region='11s')]),
            'No marker at 11 s. Inspect the later view.',
            dict(decision='SEARCH', actions=[dict(tool='point', region='13s', objective='Check later view.')]),
            'A marker is visible at 13 s.', dict(decision='FINISH'), '13',
        ])

    def prepare(self, q, frames, prompt):
        if isinstance(prompt, ProvisionalPrompt):
            images = [dict(type='image', frame_id=f['id'], seconds=f['seconds'], video=q.video) for f in frames]
            body = heico.frame_messages(q.question, images, [f['seconds'] for f in frames])[0]['content']
            body = [item['image'] if item['type']=='image' else item for item in body]
            if prompt.seconds_labels:
                for i, frame in enumerate(frames):
                    body[1 + 2*i]['text'] = f"[Frame {seconds_number(frame['seconds'])} s]\n"
            body[-1]['text'] = prompt.last_text
        else:
            body = [dict(type='text', text=prompt)]
        return SimpleNamespace(inputs=dict(messages=[dict(role='user', content=body)], input_ids=[[1,2]]),
                               metrics=dict(input_tokens=2, visual_tokens=len(frames)))

    def generate(self, prepared, max_tokens, timeout, seed):
        reply = next(self.replies)
        raw = reply if isinstance(reply, str) else json.dumps(reply)
        metrics = dict(prepared.metrics, output_tokens=3, elapsed_seconds=0.01, peak_memory_bytes=1)
        return raw, metrics, dict(hit_token_limit=False, timed_out=False)


def walkthrough(out):
    q = Request('marker-demo', 'synthetic.avi', 'segment',
                'At which named view, 00:00:11 or 00:00:13, is a marker visible? Answer in hh:mm:ss.', 10, 14)
    config = profile('Qwen3.6-27B')
    out.mkdir(parents=True, exist_ok=False)
    save(out/'config.json', dict(config, method='scripted CPU walkthrough'))
    save(out/'requests.json', [asdict(q)])
    backend = Timeline('.', '.', None)
    return trajectory(out, q, backend, ScriptedModel(), 4.0, config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    prediction = walkthrough(args.output)
    print(f"{prediction['prediction']} | frames {prediction['frame_indices']} | {prediction['acquisition_stop_reason']}")
    print('Verified trace in', args.output)
