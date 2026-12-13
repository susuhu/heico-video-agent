"""M2 request, evidence, budget and event contracts; no model/controller imports."""
import copy
import math
import re
import time
from dataclasses import asdict, dataclass

from .agent_time import number, parse_time

SCHEMA = 1
MAX_TEXT = 16384


def keys(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected.split()):
        raise ValueError(f'Expected exactly these fields: {expected}')


def text(value):
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_TEXT:
        raise ValueError('Text must be nonempty and at most 16384 characters')
    return value


def bounded_text(value, maximum):
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f'Expected nonempty text of at most {maximum} characters')
    return value


def integer(value, minimum=0, maximum=2**63 - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError('Invalid integer or budget')
    return value


def frame_ids(value, maximum=64):
    if not isinstance(value, list) or len(value) > maximum:
        raise ValueError(f'Expected at most {maximum} frame IDs')
    for item in value:
        integer(item)
    if value != sorted(set(value)):
        raise ValueError('Frame IDs must be unique and chronological')
    return value


def interval(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError('Expected two interval endpoints')
    lo, hi = map(number, value)
    if lo > hi:
        raise ValueError('Reversed interval')
    return lo, hi


@dataclass(frozen=True)
class Request:
    question_id: str
    video: str
    track: str
    question: str
    start: float
    end: float

    def __post_init__(self):
        for value in (self.question_id, self.video, self.question):
            text(value)
        # Data uses simple video filenames. Do not allow a worker path escape.
        if '/' in self.video or '\\' in self.video or self.video in ('.', '..'):
            raise ValueError('Expected a video filename')
        if self.track not in ('segment', 'procedure'):
            raise ValueError('Only Segment/Procedure are in M2 scope')
        interval((self.start, self.end))

    @classmethod
    def from_row(cls, row):
        """The sole annotation boundary: explicitly copy permitted fields only."""
        return cls(str(row['id']), row['video'], row['track'], row['question'],
                   parse_time(row['timestamp_start']).seconds,
                   parse_time(row['timestamp_end']).seconds)

    @classmethod
    def from_json(cls, value):
        keys(value, 'question_id video track question start end')
        return cls(**value)


def retrieval_args(value, request, capacity=64):
    keys(value, 'query interval_seconds count exclude_ids')
    text(value['query'])
    lo, hi = interval(value['interval_seconds'])
    if not request.start <= lo <= hi <= request.end:
        raise ValueError('Retrieval window escapes request')
    integer(value['count'], 1, min(64, capacity))
    frame_ids(value['exclude_ids'])
    return value


def validate_result(result, request, args):
    keys(result, 'frames candidate_count eligible_count fallback query_tokens query_truncated provenance selection_seconds')
    if not isinstance(result['frames'], list):
        raise ValueError('Expected frames')
    ids = []
    times = []
    lo, hi = interval(args['interval_seconds'])
    for frame in result['frames']:
        keys(frame, 'id seconds end_seconds score')
        ids.append(integer(frame['id']))
        t, end = number(frame['seconds']), number(frame['end_seconds'])
        times.append(t)
        if end <= t or not (t <= lo < end if lo == hi else lo <= t <= hi):
            raise ValueError('Frame timestamp escapes window')
        if request.start != request.end and not request.start <= t <= request.end:
            raise ValueError('Point frame escapes parent request window')
        score = frame['score']
        if score is not None and (type(score) not in (int, float) or not math.isfinite(score)
                                  or abs(score) > 1.00001):
            raise ValueError('Invalid cosine score')
    frame_ids(ids)
    if times != sorted(times) or len(ids) > args['count'] or set(ids) & set(args['exclude_ids']):
        raise ValueError('Invalid retrieved evidence quota/exclusions/order')
    for name in ('candidate_count', 'eligible_count', 'query_tokens'):
        integer(result[name])
    if result['eligible_count'] > result['candidate_count']:
        raise ValueError('Invalid candidate counts')
    if type(result['query_truncated']) is not bool or result['query_truncated'] != (result['query_tokens'] > 77):
        raise ValueError('Invalid truncation flag')
    if result['fallback'] not in (None, 'point', 'empty_candidate_grid', 'exhausted_exclusions', 'empty_native_window'):
        raise ValueError('Unknown fallback')
    number(result['selection_seconds'])
    provenance = result['provenance']
    keys(provenance, 'video index_path index_sha256 encoder candidate_fps grid_policy policy')
    if (not isinstance(provenance['video'], dict)
            or provenance['video'].get('path', '').split('/')[-1] != request.video
            or not isinstance(provenance['encoder'], dict)
            or provenance['candidate_fps'] != 2.0
            or provenance['grid_policy'] != 'displayed-frame-plus-last-v1'
            or provenance['policy'] != 'aks-balanced-v1'):
        raise ValueError('Invalid retrieval provenance')
    if (not isinstance(provenance['index_sha256'], str)
            or not re.fullmatch('[0-9a-f]{64}', provenance['index_sha256'])
            or not isinstance(provenance['index_path'], str)):
        raise ValueError('Invalid index identity')
    return result


@dataclass(frozen=True)
class Limits:
    unique_frames: int = 64
    presentations: int = 128
    inspections: int = 3
    retrieval_calls: int = 3

    def __post_init__(self):
        integer(self.unique_frames, 1, 64)
        integer(self.presentations, 1, 128)
        integer(self.inspections, 1, 3)
        integer(self.retrieval_calls, 1, 3)


class EvidenceState:
    """One request, sequential calls. Charge attempts before external work.

    Failed calls retain reservations as consumed cost. Unknown token totals remain
    None. Model execution and action parsing belong to M3, not this ledger.
    """

    def __init__(self, request, run_id, limits=Limits()):
        if not isinstance(request, Request):
            raise ValueError('Expected allowlisted Request')
        self.request, self.run_id, self.limits = request, text(run_id), limits
        self.frames, self.inspected, self.calls, self.events = {}, set(), [], []
        self.retrieval_calls = 0
        self.retrieval_seconds = 0.0
        self.presentations = 0
        self.pending = None
        self.stop_reason = None

    def snapshot(self):
        frames = [self.frames[i] for i in sorted(self.frames)]
        times = [f['seconds'] for f in frames]
        # Gaps are sampling gaps, never certified evidence of absence.
        points = [self.request.start, *[max(self.request.start, t) for t in times], self.request.end]
        costs = {}
        for key in ('input_tokens', 'visual_tokens', 'output_tokens', 'elapsed_seconds'):
            values = [call['metrics'].get(key) for call in self.calls]
            costs[key] = None if any(v is None for v in values) else sum(values)
        return dict(request=asdict(self.request), frames=copy.deepcopy(frames),
                    inspected_ids=sorted(self.inspected), unique_frames=len(frames),
                    sampling_gaps_seconds=[b-a for a, b in zip(points, points[1:])],
                    presentations=self.presentations, model_calls=len(self.calls),
                    retrieval_calls=self.retrieval_calls, costs=costs,
                    retrieval_seconds=self.retrieval_seconds,
                    stop_reason=self.stop_reason)

    def event(self, tool, arguments, result=None, error=None, call_id=None, model=None):
        event = dict(schema=SCHEMA, run_id=self.run_id, question_id=self.request.question_id,
                     event_id=len(self.events), step_id=self.retrieval_calls, call_id=call_id,
                     tool=tool, arguments=copy.deepcopy(arguments), result=copy.deepcopy(result),
                     error=error, model=copy.deepcopy(model), state=self.snapshot())
        self.events.append(event)
        return copy.deepcopy(event)

    def active(self):
        if self.stop_reason or self.pending is not None:
            raise ValueError('State is stopped or a model call is pending')

    def capacity(self):
        pending_inspection = len(set(self.frames) - self.inspected)
        return max(0, min(self.limits.unique_frames - len(self.frames),
                          (self.limits.presentations - self.presentations
                           - len(self.frames) - pending_inspection) // 2))

    def retrieve(self, backend, arguments):
        try:
            self.active()
            retrieval_args(arguments, self.request, self.capacity())
            if self.retrieval_calls >= self.limits.retrieval_calls:
                raise ValueError('Retrieval call budget exhausted')
            if sum(c['kind'] == 'inspect' for c in self.calls) >= self.limits.inspections:
                raise ValueError('Inspection call budget exhausted')
        except ValueError as exc:
            # Do not copy unknown/forbidden input fields into a runtime trace.
            self.event('retrieve_rejected', {}, error=str(exc))
            raise
        args = copy.deepcopy(arguments)
        args['exclude_ids'] = sorted(set(args['exclude_ids']) | set(self.frames))
        self.retrieval_calls += 1
        started = time.perf_counter()
        try:
            result = validate_result(backend.retrieve(self.request, args), self.request, args)
            for frame in result['frames']:
                self.frames[frame['id']] = copy.deepcopy(frame)
            self.retrieval_seconds += time.perf_counter() - started
            self.event('retrieve', args, result)
            return copy.deepcopy(result)
        except Exception as exc:
            self.retrieval_seconds += time.perf_counter() - started
            self.event('retrieve', args, error=f'{type(exc).__name__}: {exc}')
            raise

    def begin_call(self, kind, ids, model_inputs):
        """Reserve before invoking a model; model_inputs must be the actual prompt."""
        self.active()
        frame_ids(ids)
        if kind == 'plan':
            if ids or self.calls or self.retrieval_calls:
                raise ValueError('Planning must be text-only and precede acquisition')
        elif not ids or not set(ids) <= set(self.frames):
            raise ValueError('Model call requires acquired frames')
        if kind not in ('plan', 'inspect', 'final'):
            raise ValueError('Unknown call kind')
        if kind == 'inspect' and sum(c['kind'] == kind for c in self.calls) >= self.limits.inspections:
            raise ValueError('Inspection call budget exhausted')
        if kind == 'final' and (ids != sorted(self.frames) or any(c['kind'] == kind for c in self.calls)):
            raise ValueError('Final call requires chronological union and a free final slot')
        reserve = len(self.frames) if kind == 'inspect' else 0
        if self.presentations + len(ids) + reserve > self.limits.presentations:
            raise ValueError('Presentation budget would consume final reserve')
        self.presentations += len(ids)
        call = dict(kind=kind, frame_ids=list(ids), status='pending', metrics={},
                    inputs=copy.deepcopy(model_inputs), raw_output=None)
        self.calls.append(call)
        self.pending = len(self.calls) - 1
        self.event(kind + '_start', {'frame_ids': ids}, call_id=self.pending,
                   model={'inputs': model_inputs, 'raw_output': None})
        return self.pending

    def end_call(self, call_id, raw_output, metrics, citations=(), error=None):
        if self.pending is None or type(call_id) is not int or call_id != self.pending:
            raise ValueError('Unknown/completed call')
        call = self.calls[call_id]
        allowed = {'input_tokens', 'visual_tokens', 'output_tokens', 'elapsed_seconds', 'peak_memory_bytes'}
        if not isinstance(metrics, dict) or set(metrics) - allowed:
            raise ValueError('Unknown cost field')
        for key, value in metrics.items():
            if value is not None:
                number(value) if key == 'elapsed_seconds' else integer(value)
        if (metrics.get('visual_tokens') is not None and metrics.get('input_tokens') is not None
                and metrics['visual_tokens'] > metrics['input_tokens']):
            raise ValueError('Visual tokens exceed total input tokens')
        frame_ids(list(citations))
        if not set(citations) <= set(call['frame_ids']):
            raise ValueError('Citations must reference images in this call')
        if raw_output is not None and not isinstance(raw_output, str):
            raise ValueError('Expected raw output text')
        if not error and raw_output is None:
            raise ValueError('Successful calls require the actual raw output')
        call.update(status='failed' if error else 'complete', metrics=dict(metrics), raw_output=raw_output)
        if call['kind'] == 'inspect' and not error:
            self.inspected.update(call['frame_ids'])
        if call['kind'] == 'final':
            self.stop_reason = 'final_failed' if error else 'finished'
        self.pending = None
        self.event(call['kind'] + '_end', {'frame_ids': call['frame_ids']},
                   result={'citations': list(citations), 'metrics': metrics}, error=error,
                   call_id=call_id, model={'inputs': call['inputs'], 'raw_output': raw_output})

    def stop(self, reason):
        self.active()
        self.stop_reason = text(reason)
        self.event('stop', {}, result={'reason': reason})
