"""Version 2 retrieval wire contract. The model never supplies exclusions or paths."""

import time

import numpy as np

from .agent_retrieval import RetrievalBackend
from .agent_tools import bounded_text, frame_ids, integer, interval, keys, validate_result
from .agent_worker import RetrievalWorker


def check_action(action, request):
    if not isinstance(action, dict):
        raise ValueError('Expected an action object')
    tool = action.get('tool')
    extras = {'point': '', 'uniform': '', 'aks': 'query', 'native': 'anchor direction'}
    if tool not in extras:
        raise ValueError('Unknown tool')
    keys(action, 'tool rid objective region quota ' + extras[tool])
    for field in ('rid', 'objective'):
        bounded_text(action[field], 512)
    lo, hi = interval(action['region'])
    if not request.start <= lo <= hi <= request.end:
        raise ValueError('Region outside the absolute request window')
    integer(action['quota'], 1, 64)
    if tool == 'point' and (lo != hi or action['quota'] != 1):
        raise ValueError('Point requires one displayed frame at one instant')
    if tool != 'point' and lo == hi:
        raise ValueError('Use a point lookup for an instant')
    if tool == 'native':
        if action['anchor'] not in ('start', 'end'):
            integer(action['anchor'])
        if action['direction'] not in ('forward', 'backward'):
            raise ValueError('Unknown native read direction')
    if tool == 'aks':
        bounded_text(action['query'], 16384)
    return action


def arguments(args, request):
    keys(args, 'action exclude_ids')
    check_action(args['action'], request)
    frame_ids(args['exclude_ids'], maximum=96)


def result_check(result, request, args):
    action = args['action']
    validate_result(
        result,
        request,
        dict(interval_seconds=action['region'], count=action['quota'], exclude_ids=args['exclude_ids']),
    )
    if action['tool'] == 'native':
        ids = [f['id'] for f in result['frames']]
        if any(b != a + 1 for a, b in zip(ids, ids[1:])):
            raise ValueError('Nonconsecutive native read')
    return result


class AdaptiveWorker(RetrievalWorker):
    schema = 2
    check_arguments = staticmethod(arguments)
    check_result = staticmethod(result_check)


class AdaptiveBackend(RetrievalBackend):
    def retrieve(self, request, args):
        arguments(args, request)
        action, exclude = args['action'], args['exclude_ids']
        tool, count = action['tool'], action['quota']
        lo, hi = action['region']
        if tool in ('point', 'aks'):
            result = self.select(
                request,
                dict(
                    interval_seconds=[lo, hi], query=action.get('query', ''), count=count, exclude_ids=exclude
                ),
            )
        else:
            started = time.perf_counter()
            pts, _, _, provenance = self.load(request.video)
            if not pts[0, 0] <= request.start <= request.end <= pts[-1, 1]:
                raise ValueError('Request outside timeline')
            if exclude and exclude[-1] >= len(pts):
                raise ValueError('Exclusion outside timeline')
            native = np.flatnonzero((pts[:, 0] >= lo) & (pts[:, 0] <= hi))
            available = native[~np.isin(native, exclude)]
            if tool == 'uniform':
                n = min(count, len(available))
                selected = [int(available[i * (len(available) - 1) // max(1, n - 1)]) for i in range(n)]
            else:
                selected = []
                if len(native):
                    anchor = action['anchor']
                    anchor = {'start': int(native[0]), 'end': int(native[-1])}.get(anchor, anchor)
                    if not native[0] <= anchor <= native[-1]:
                        raise ValueError('Native anchor outside region')
                    step = 1 if action['direction'] == 'forward' else -1
                    for i in range(anchor, anchor + count * step, step):
                        if not native[0] <= i <= native[-1] or i in exclude:
                            break
                        selected.append(i)
                    selected.sort()
            result = dict(
                frames=[
                    dict(id=i, seconds=float(pts[i, 0]), end_seconds=float(pts[i, 1]), score=None)
                    for i in selected
                ],
                candidate_count=len(native),
                eligible_count=len(available),
                query_tokens=0,
                query_truncated=False,
                provenance=provenance,
                fallback=(
                    None if selected else ('exhausted_exclusions' if len(native) else 'empty_native_window')
                ),
                selection_seconds=time.perf_counter() - started,
            )
        return result_check(result, request, args)
