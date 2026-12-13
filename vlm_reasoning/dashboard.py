"""Local, read-only saved-trace dashboard. No model or evaluator imports."""
import argparse
import csv
import io
import json
import math
import time
from collections import Counter
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .agent_time import TimeValue, format_time


def records(path, size, issues):
    """Stream up to the captured EOF, even if an active writer appends more."""
    with path.open('rb') as stream:
        offset = 0
        n = 0
        while offset < size:
            line = stream.readline(size - offset)
            if not line:
                raise ValueError(f'{path.name} was truncated; refresh the view')
            start = offset
            offset += len(line)
            n += 1
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError) as exc:
                if offset == size and not line.endswith(b'\n'):
                    issues.append(f'{path.name}: unfinished trailing record ignored')
                    break
                raise ValueError(f'{path.name}:{n}: corrupt record ({exc})') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path.name}:{n}: expected an object')
            yield start, offset, row


def snapshot(path):
    issues = []
    if not path.exists():
        return [], [f'Missing {path.name}']
    return [row for _, _, row in records(path, path.stat().st_size, issues)], issues


def validate_event(event, expected_id):
    adaptive = event.get('schema') == 2 and (event.get('state') or {}).get('controller') in ('adaptive-v1','provisional-qa-v1')
    if type(event.get('schema')) is not int or not (event['schema'] == 1 or adaptive):
        raise ValueError('Unsupported event schema')
    required = {'run_id', 'question_id', 'event_id', 'step_id', 'call_id', 'tool',
                'arguments', 'result', 'error', 'model', 'state'}
    if not required <= event.keys() or not isinstance(event['state'], dict):
        raise ValueError('Malformed event')
    if (not isinstance(event['state'].get('request'), dict)
            or not isinstance(event['arguments'], dict)
            or not isinstance(event['tool'], str)
            or not isinstance(event['state'].get('frames'), list)):
        raise ValueError('Malformed event state/arguments')
    qid = str(event['question_id'])
    if type(event['event_id']) is not int or event['event_id'] != expected_id:
        raise ValueError(f'Duplicate, missing or out-of-order event for {qid}')
    if str(event['state']['request'].get('question_id')) != qid:
        raise ValueError('Event/request identity mismatch')


def read_events(path):
    rows, issues = snapshot(path)
    sequences, run_ids = {}, set()
    for event in rows:
        qid = str(event.get('question_id'))
        seq = sequences.setdefault(qid, [])
        validate_event(event, len(seq))
        seq.append(event)
        run_ids.add(event['run_id'])
    if len(run_ids) > 1:
        raise ValueError('Mixed run identities in event file')
    return sequences, issues


# Baseline annotations are deliberately excluded from the runtime response.
PREDICTION_FIELDS = '''question_id video video_id track question timestamp_start timestamp_end
prediction raw_output reasoning thinking thinking_complete hit_token_limit frame_indices
frame_timestamps_seconds sampled_frames input_tokens visual_tokens generated_tokens
latency preprocess_seconds generation_seconds peak_gpu_allocated_gib selection
selection_plus_inference_seconds serialization final_error controller_schema
acquisition_stop_reason stop_reason trace_last_event_id state'''.split()


def runtime_prediction(row):
    return {key: row[key] for key in PREDICTION_FIELDS if key in row}


def read_run(path):
    """An explicit run directory, never a recursive scan of checkpoints or videos."""
    events = path / 'events.jsonl'
    groups, issues = read_events(events) if events.exists() else ({}, [])
    rows, warnings = snapshot(path / 'predictions.jsonl')
    issues.extend(warnings)
    predictions = {}
    for row in rows:
        if 'question_id' not in row:
            raise ValueError('Prediction missing question_id')
        qid = str(row['question_id'])
        if qid in predictions:
            raise ValueError(f'Duplicate prediction {qid}')
        predictions[qid] = row
    config = None
    config_path = path / 'config.json'
    if config_path.exists():
        config = json.loads(config_path.read_text())
    else:
        issues.append('Missing config.json; configuration parity unknown')
    return groups, predictions, config, issues


def question_trace(events, row):
    prediction = runtime_prediction(row) if row is not None else None
    terminal = next((e['result'] for e in reversed(events) if e['tool'] == 'prediction'), None)
    if prediction is None and terminal is not None:
        prediction = runtime_prediction(terminal)
    state = events[-1]['state'] if events else (prediction or {}).get('state', {})
    request = state.get('request') or {k: (prediction or {}).get(k) for k in
                                     ('question_id', 'video', 'video_id', 'track', 'question',
                                      'timestamp_start', 'timestamp_end')}
    frames = [dict(f) for f in state.get('frames', [])]
    issues = []
    if not frames and prediction:
        ids, times = prediction.get('frame_indices', []), prediction.get('frame_timestamps_seconds', [])
        if len(ids) != len(times):
            issues.append('Frame ID/timestamp lengths differ')
        frames = [dict(id=i, seconds=t, score=None) for i, t in zip(ids, times)]
    starts = [e for e in events if e['tool'] in ('plan_start', 'inspect_start', 'provisional_start', 'select_start', 'select_correction_start', 'final_start')]
    ends = {e['call_id']: e for e in events if e['tool'] in ('plan_end', 'inspect_end', 'provisional_end', 'select_end', 'select_correction_end', 'final_end')}
    calls = [dict(call_id=e['call_id'], kind=e['tool'].removesuffix('_start'),
                  frame_ids=e['arguments']['frame_ids'],
                  metrics=(ends.get(e['call_id'], {}).get('result') or {}).get('metrics', {}),
                  error=ends.get(e['call_id'], {}).get('error'),
                  status=('failed' if ends[e['call_id']].get('error') else 'complete')
                  if e['call_id'] in ends else 'pending') for e in starts]
    if not events and prediction:
        calls = [dict(call_id=0, kind='final', frame_ids=prediction.get('frame_indices', []),
                      metrics={k: prediction.get(v) for k, v in dict(input_tokens='input_tokens',
                               visual_tokens='visual_tokens', output_tokens='generated_tokens',
                               elapsed_seconds='generation_seconds',
                               peak_gpu_allocated_gib='peak_gpu_allocated_gib').items()},
                      status='saved one-shot', error=None)]
    counts = Counter(i for c in calls for i in c['frame_ids'])
    for frame in frames:
        fid = frame['id']
        retrieved = [e['step_id'] for e in events if e['tool'] == 'retrieve'
                     and any(f['id'] == fid for f in (e.get('result') or {}).get('frames', []))]
        inspected = [c['call_id'] for c in calls if c['kind'] in ('inspect','provisional') and fid in c['frame_ids']]
        frame.update(timestamp_hms=format_time(TimeValue('timestamp', frame['seconds'])),
                     acquisition_steps=retrieved, inspection_calls=inspected,
                     final_calls=[c['call_id'] for c in calls if c['kind'] == 'final' and fid in c['frame_ids']],
                     presentations=counts[fid], repeated=counts[fid] > 1)
    totals = dict(unique_frames=len(frames), presentations=sum(counts.values()), model_calls=len(calls))
    for key in ('input_tokens', 'visual_tokens', 'output_tokens', 'elapsed_seconds'):
        values = [c['metrics'].get(key) for c in calls]
        totals[key] = sum(values) if (values or events) and all(v is not None for v in values) else None
    if not events and prediction and 'frame_indices' not in prediction:
        totals.update(unique_frames=None, presentations=None)
    if events:
        for key, value in totals.items():
            saved = state.get(key) if key in ('unique_frames', 'presentations', 'model_calls') else state.get('costs', {}).get(key)
            if saved != value and not (isinstance(saved, (int, float)) and isinstance(value, (int, float))
                                       and math.isclose(saved, value, abs_tol=1e-6)):
                issues.append(f'Cost mismatch {key}: events={value}, saved={saved}')
        if row is not None and terminal is not None:
            for key in ('prediction', 'frame_indices', 'frame_timestamps_seconds', 'state', 'trace_last_event_id'):
                if row.get(key) != terminal.get(key):
                    issues.append(f'Prediction/event mismatch: {key}')
        if row is not None and terminal is None:
            issues.append('Prediction present but terminal event missing')
    elif prediction and prediction.get('controller_schema'):
        issues.append('Agent events missing; saved prediction alone cannot verify the trajectory')
    return dict(request=request, prediction=prediction, frames=frames, calls=calls,
                totals=totals, saved_state=state, events=events, issues=issues,
                completion=('complete' if terminal is not None else 'partial') if events
                else ('complete' if prediction else 'partial'),
                stop_reason=(prediction or {}).get('acquisition_stop_reason') or state.get('stop_reason'),
                errors=[e['error'] for e in events if e.get('error')])


def saved_scores(path):
    """Read official results only for the offline views; never score predictions."""
    scores = {}
    for file in sorted(path.glob('*/results.csv')) + sorted(path.glob('results.csv')):
        with file.open(newline='') as stream:
            for score in csv.DictReader(stream):
                qid = score.get('qID')
                if not qid:
                    raise ValueError(f'Missing qID in {file}')
                if qid in scores:
                    raise ValueError(f'Duplicate official score for {qid}')
                scores[qid] = dict(source=str(file), result=score)
    return scores


def verdict(official, row):
    if official is None:
        return dict(status='not_scored', label='Not scored',
                    explanation='No official score is saved for this question. Correctness is unknown.')
    score = official['result']
    video = (row or {}).get('video') or (row or {}).get('video_id')
    if video and score.get('video') and video != score['video']:
        return dict(status='unknown', label='Score mismatch',
                    explanation='The saved score names a different video. Correctness is unknown.')
    value = str(score.get('correctness', '')).strip().lower()
    if value in ('true', 'false', '1', '0'):
        correct = value in ('true', '1')
        return dict(status='correct' if correct else 'incorrect', label='Correct' if correct else 'Incorrect',
                    explanation='Saved official FOCUS result; the viewer did not evaluate this answer.')
    return dict(status='unknown', label='Score unavailable',
                explanation='A result exists, but its correctness field is missing or unrecognized.')


def method_name(config, events, row):
    if events or (row or {}).get('controller_schema'):
        return 'Agent'
    config = config or {}
    selection = (row or {}).get('selection') or config.get('retrieval', {}).get('selection')
    if selection:
        return {'aks': 'AKS', 'aks-neighborhood': 'AKS + neighborhoods', 'uniform': 'Uniform'}.get(selection, selection)
    if 'selection_manifest' in config and config['selection_manifest'] is None:
        return 'Uniform'
    return 'One-shot'


def comparison_settings(config, trace):
    """Align recorded field aliases, without inferring missing settings or parity."""
    config = config or {}
    start = next((e['arguments'] for e in trace['events'] if e['tool'] == 'controller_start'), {})
    limits = config.get('limits') or start.get('limits') or {}
    return {
        'Method': method_name(config, trace['events'], trace['prediction']),
        'Controller': start.get('controller_schema') or config.get('controller'),
        'Model path': config.get('model_path', config.get('model')),
        'Adapter path': config.get('adapter_path', config.get('adapter')),
        'Adapter SHA-256': config.get('adapter_sha256'),
        'Decoding': config.get('decoding'),
        'Thinking': config.get('thinking'),
        'Unique frame cap': config.get('frames', start.get('evidence_limits', {}).get('unique_frames')),
        'Final output token cap': config.get('max_new_tokens', limits.get('final_tokens')),
        'Seed': config.get('seed'),
        'Seed policy': config.get('prediction_seed_policy'),
        'Image max side': config.get('max_image_side'),
        'Annotation SHA-256': config.get('annotation_sha256'),
        'Question-set SHA-256': config.get('question_ids_sha256', config.get('ids_sha256')),
    }


def offline_evaluation(path, qid, row):
    """Only this separate route exposes labels and saved official score files."""
    official = saved_scores(path).get(qid)
    summary = path / 'summary.json'
    return dict(reference={k: row.get(k) for k in ('answer', 'answer_format', 'primary_capability', 'ood')}
                if row else None, official=official, verdict=verdict(official, row),
                saved_summary=json.loads(summary.read_text()) if summary.exists() else None,
                note='Saved official results only. Missing correctness is unknown; no scoring is run.')


def thumbnail(trace, fid, video_root):
    """No disk cache. Verify recorded fingerprint when present and always check PTS."""
    from .video import read_images, window_reader
    frame = next(f for f in trace['frames'] if f['id'] == fid)
    identities = [(e.get('result') or {}).get('provenance', {}).get('video')
                  for e in trace['events'] if e['tool'] == 'retrieve']
    identities = [v for v in identities if v]
    request = trace['request']
    video = request.get('video') or request.get('video_id')
    if not video or Path(video).name != video:
        raise ValueError('Missing or invalid video identity')
    source = video_root / video if video_root else Path(identities[0]['path']) if identities else None
    if source is None or not source.is_file():
        raise ValueError('Media missing; supply --video-root')
    stat = source.stat()
    for identity in identities:
        if (Path(identity['path']).name != video or identity.get('size') != stat.st_size
                or identity.get('mtime_ns') != stat.st_mtime_ns):
            raise ValueError('Media fingerprint mismatch')
    reader = window_reader(str(source))
    if not 0 <= fid < len(reader) or abs(float(reader.get_frame_timestamp(fid)[0]) - frame['seconds']) > 1e-6:
        raise ValueError('Media native timestamp mismatch')
    output = io.BytesIO()
    read_images(reader, [fid], max_side=224)[0].save(output, format='JPEG')
    return output.getvalue(), 'fingerprint + timestamp verified' if identities else 'timestamp verified; historical fingerprint unknown'


PAGE_SIZE = 200


class RecordIndex:
    """Only offsets and searchable request fields survive the initial JSONL scan."""
    def __init__(self, path, size):
        self.path = path
        self.spans = {}
        self.questions = {}
        self.issues = []
        if size is None:
            self.issues.append(f'Missing {path.name}')
            return
        events = path.name == 'events.jsonl'
        counts = Counter()
        identities = set()
        for start, end, row in records(path, size, self.issues):
            qid = str(row.get('question_id'))
            if events:
                validate_event(row, counts[qid])
                counts[qid] += 1
                identities.add(row['run_id'])
                if len(identities) > 1:
                    raise ValueError('Mixed run identities in event file')
                request = row['state']['request']
            else:
                if 'question_id' not in row:
                    raise ValueError('Prediction missing question_id')
                if qid in self.spans:
                    raise ValueError(f'Duplicate prediction {qid}')
                request = row
            self.questions[qid] = (request.get('track'), request.get('question'), request.get('video') or request.get('video_id'))
            spans = self.spans.setdefault(qid, [])
            if spans and spans[-1][1] == start:
                spans[-1] = (spans[-1][0], end)
            else:
                spans.append((start, end))

    def question(self, qid):
        if qid not in self.spans:
            return []
        result = []
        with self.path.open('rb') as stream:
            for start, end in self.spans[qid]:
                stream.seek(start)
                block = stream.read(end - start)
                if len(block) != end - start:
                    raise ValueError(f'{self.path.name} changed; refresh the view')
                for line in block.splitlines():
                    row = json.loads(line)
                    if str(row['question_id']) != qid:
                        raise ValueError(f'{self.path.name} changed; refresh the view')
                    result.append(row)
        return result


def file_stamp(path):
    try:
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size
    except FileNotFoundError:
        return None


@lru_cache(maxsize=80)
def cached_index(path, stamp):
    return RecordIndex(path, stamp[-1] if stamp else None)


def index_for(path):
    return cached_index(path, file_stamp(path))


@lru_cache(maxsize=8)
def batch_members(manifest, stamp, size):
    ids = [str(row['question_id']) for row in json.loads(manifest.read_text())]
    if len(ids) != len(set(ids)) or size <= 0:
        raise ValueError('Invalid full-test batch manifest')
    return ({qid: i // size for i, qid in enumerate(ids)},
            [ids[i:i+size] for i in range(0, len(ids), size)])


class RunView:
    def __init__(self, path):
        self.path = path
        self.predictions = index_for(path/'predictions.jsonl')
        self.issues = list(self.predictions.issues)
        config = path/'config.json'
        self.config = json.loads(config.read_text()) if config.exists() else {}
        if not config.exists():
            self.issues.append('Missing config.json; configuration parity unknown')
        self.arm = self.config.get('arm')
        self.batches = None
        self.events = None
        self.parts = {}
        self.questions = self.predictions.questions
        if (self.config.get('split') == 'test' and self.arm in ('react-forced', 'react-autonomous')
                and path.name == self.arm + '_scored' and (path.parent/self.arm).is_dir()):
            manifest = path/'requests.json'
            self.batches, self.members = batch_members(manifest, file_stamp(manifest), self.config['batch_size'])
            if self.batches.keys() != self.questions.keys():
                raise ValueError('Merged predictions differ from the batch manifest')
        elif (path/'events.jsonl').exists():
            self.events = index_for(path/'events.jsonl')
            self.issues.extend(self.events.issues)
            self.questions = self.events.questions | self.questions

    def read_question(self, qid):
        if qid not in self.questions:
            raise ValueError('Unknown question')
        index = self.events
        if self.batches is not None:
            batch = self.batches[qid]
            if batch not in self.parts:
                native = self.path.parent/self.arm/f'batch-{batch:03}'/'verified'/self.arm
                part = index_for(native/'events.jsonl')
                if part.issues or list(part.questions) != self.members[batch]:
                    raise ValueError(f'Incomplete or mismatched verified trace batch {batch}')
                self.parts[batch] = part
            index = self.parts[batch]
        rows = self.predictions.question(qid)
        return (index.question(qid) if index else []), (rows[0] if rows else None)

    def page(self, page, search, track, outcome, scores):
        selected = []
        for qid, (kind, question, video) in self.questions.items():
            if (track and kind != track) or (search and search not in f'{qid} {question or ""}'.lower()):
                continue
            if outcome and scores is not None:
                if verdict(scores.get(qid), {'video': video})['status'] != outcome:
                    continue
            selected.append(qid)
        pages = max(1, (len(selected) + PAGE_SIZE - 1) // PAGE_SIZE)
        page = min(page, pages-1)
        questions = []
        method = method_name(self.config, self.batches is not None or self.events is not None, None)
        for qid in selected[page*PAGE_SIZE:(page+1)*PAGE_SIZE]:
            events, row = self.read_question(qid)
            trace = question_trace(events, row)
            method = method_name(self.config, events, row)
            question = dict(id=qid, track=trace['request'].get('track'), question=trace['request'].get('question'),
                            completion=trace['completion'], stop_reason=trace['stop_reason'],
                            errors=bool(trace['errors'] or trace['issues']))
            if scores is not None:
                question['verdict'] = verdict(scores.get(qid), row)
            questions.append(question)
        return dict(name=f'{method} · {self.path.name}', path=str(self.path), issues=self.issues,
                    questions=questions, total=len(self.questions), matches=len(selected), page=page, pages=pages)


def make_handler(paths, video_root=None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            started = time.perf_counter()
            url = urlparse(self.path)
            args = parse_qs(url.query)
            try:
                if url.path == '/':
                    return self.reply(Path(__file__).with_name('dashboard.html').read_bytes(), 'text/html')
                if url.path in ('/api/runs', '/api/review-runs'):
                    data = []
                    page = int(args.get('page', ['0'])[0])
                    if page < 0:
                        raise ValueError('Invalid question page')
                    for index, path in enumerate(paths):
                        try:
                            view = RunView(path)
                            scores = saved_scores(path) if url.path == '/api/review-runs' else None
                            listing = view.page(page, args.get('search', [''])[0].lower(), args.get('track', [''])[0],
                                                args.get('outcome', [''])[0], scores)
                            data.append(dict(id=index, **listing))
                        except (ValueError, OSError, KeyError, TypeError) as exc:
                            data.append(dict(id=index, path=str(path), questions=[], issues=[str(exc)]))
                elif url.path in ('/api/trace', '/api/offline', '/api/thumbnail'):
                    index = int(args['run'][0])
                    if not 0 <= index < len(paths):
                        raise ValueError('Unknown run')
                    path, qid = paths[index], args['question'][0]
                    view = RunView(path)
                    if qid not in view.questions:
                        raise ValueError('Unknown question')
                    if url.path == '/api/offline':
                        rows = view.predictions.question(qid)
                        data = offline_evaluation(path, qid, rows[0] if rows else None)
                    else:
                        trace = question_trace(*view.read_question(qid))
                        if url.path == '/api/thumbnail':
                            payload, identity = thumbnail(trace, int(args['frame'][0]), video_root)
                            return self.reply(payload, 'image/jpeg', extra={'X-Media-Identity': identity})
                        data = dict(trace, config=view.config, settings=comparison_settings(view.config, trace),
                                    path=str(path), run_issues=view.issues)
                else:
                    return self.reply(b'Not found', 'text/plain', 404)
                self.reply(json.dumps(data, allow_nan=False).encode(), 'application/json',
                           extra={'X-Viewer-Seconds': str(time.perf_counter() - started)})
            except (ValueError, OSError, KeyError, TypeError, StopIteration, ImportError, RuntimeError) as exc:
                self.reply(json.dumps({'error': str(exc)}).encode(), 'application/json', 400)

        def reply(self, body, mime, status=200, extra=None):
            self.send_response(status)
            self.send_header('Content-Type', mime + ('; charset=utf-8' if mime != 'image/jpeg' else ''))
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+', help='Directories containing events.jsonl and/or predictions.jsonl')
    parser.add_argument('--video-root', type=Path, help='Local videos directory (required for legacy thumbnails)')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    server = HTTPServer(('127.0.0.1', args.port), make_handler([p.resolve() for p in args.runs], args.video_root))
    print(f'Trace dashboard: http://127.0.0.1:{server.server_port} (read-only)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
