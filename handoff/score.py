"""Offline scoring of a completed, single-question handoff run."""
from dataclasses import asdict
import json
from types import SimpleNamespace

from .io import assets, check_hash, profile, read, save
from vlm_reasoning import heico
from vlm_reasoning.agent_tools import Request


def joined_prediction(folder, rows):
    [request] = read(folder / 'requests.json')
    q = Request.from_json(request)
    [pred] = [json.loads(line) for line in (folder / 'predictions.jsonl').read_text().splitlines()]
    [row] = [row for row in rows if str(row['id']) == q.question_id]
    if Request.from_row(row) != q or any(pred[k] != request[k] for k in ('video','question','track','question_id')):
        raise ValueError('Prediction and official request differ')
    if 'state' in pred:
        if pred['state']['request'] != asdict(q):
            raise ValueError('Trajectory belongs to a different request')
    elif (heico.seconds(pred['timestamp_start']), heico.seconds(pred['timestamp_end'])) != (q.start, q.end):
        raise ValueError('Baseline window differs from official request')
    return dict(row, **pred)


def score(args):
    a = assets(args.assets)
    [request] = read(args.run / 'requests.json')
    track = Request.from_json(request).track
    rows = heico.read_rows(a['data'], [track], args.split)
    record = joined_prediction(args.run, rows)
    judge = a['judge']
    for name, digest in profile('Qwen3.5-4B')['weights'].items():
        check_hash(judge / name, digest)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / 'config.json', dict(source=str(args.run.absolute()), split=args.split, seed=2026,
                                          judge_revision=profile('Qwen3.5-4B')['revision']))
    with (args.output / 'predictions.jsonl').open('x') as stream:
        stream.write(json.dumps(record, allow_nan=False) + '\n')
    heico.score(SimpleNamespace(output=args.output, tracks=[track], seed=2026, judge_model=str(judge)))
