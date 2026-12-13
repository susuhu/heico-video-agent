"""Persistent CPU PeskaVLP worker. Run only in the retrieval compatibility overlay."""
import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import retrieval as r
from .agent_tools import SCHEMA, Request, keys, retrieval_args, validate_result
from .agent_worker import strict_json as decode_json

MAX_MESSAGE = 1024 * 1024


class RetrievalBackend:
    def __init__(self, data, index, encoder):
        self.data, self.index, self.encoder = Path(data), Path(index), encoder
        self.cached = None

    def load(self, video):
        path = r.index_path(self.index, video)
        identity = (r.fingerprint(path), r.fingerprint(self.data / 'videos' / video))
        if self.cached is None or self.cached[0] != identity:
            metadata, pts, ids, features = r.load_index(path)
            if (metadata.get('encoder') != self.encoder.provenance
                    or metadata.get('video') != identity[1]
                    or metadata.get('candidate_fps') != 2.0
                    or metadata.get('grid_policy') != 'displayed-frame-plus-last-v1'
                    or features.ndim != 2 or pts[0, 0] < 0):
                raise ValueError('Index encoder/video/grid provenance mismatch')
            provenance = dict(video=metadata['video'], index_path=str(path.resolve()),
                              index_sha256=r.sha256(path), encoder=metadata['encoder'],
                              candidate_fps=metadata['candidate_fps'], grid_policy=metadata['grid_policy'],
                              policy='aks-balanced-v1')
            self.cached = (identity, pts, ids, features, provenance)
        return self.cached[1:]

    def retrieve(self, request, args):
        retrieval_args(args, request)
        return validate_result(self.select(request, args), request, args)

    def select(self, request, args):
        started = time.perf_counter()
        pts, ids, features, provenance = self.load(request.video)
        lo, hi = args['interval_seconds']
        if not pts[0, 0] <= request.start <= request.end <= pts[-1, 1]:
            raise ValueError('Request window outside native video timeline')
        if any(i >= len(pts) for i in args['exclude_ids']):
            raise ValueError('Excluded ID outside video')
        mask = (pts[ids, 0] >= lo) & (pts[ids, 0] <= hi)
        candidate_count = int(mask.sum())
        eligible = mask & ~np.isin(ids, args['exclude_ids'])
        candidates = ids[eligible]
        chosen, scores, fallback, tokens = [], {}, None, 0
        if lo == hi:
            i = int(np.searchsorted(pts[:, 0], lo, side='right') - 1)
            if i < 0 or not pts[i, 0] <= lo < pts[i, 1]:
                raise ValueError('Point outside video')
            chosen = [] if i in args['exclude_ids'] else [i]
            fallback = 'point' if chosen else 'exhausted_exclusions'
        elif candidate_count == 0:
            native = np.flatnonzero((pts[:, 0] >= lo) & (pts[:, 0] <= hi))
            available = native[~np.isin(native, args['exclude_ids'])]
            if len(available):
                positions = np.linspace(0, len(available)-1, min(args['count'], len(available)), dtype=int)
                chosen = available[positions].tolist()
                fallback = 'empty_candidate_grid'
            else:
                fallback = 'exhausted_exclusions' if len(native) else 'empty_native_window'
        elif not len(candidates):
            fallback = 'exhausted_exclusions'
        else:
            embedding, tokens = self.encoder.text(args['query'])
            embedding = np.asarray(embedding)
            if (embedding.shape != (features.shape[1],) or not np.isfinite(embedding).all()
                    or not np.isclose(np.linalg.norm(embedding), 1, atol=1e-5)):
                raise ValueError('Invalid query embedding')
            similarities = features[eligible] @ embedding
            positions = r.aks_indices(similarities, args['count'])
            chosen = candidates[positions].tolist()
            scores = {int(candidates[p]): float(similarities[p]) for p in positions}
        result = dict(frames=[dict(id=i, seconds=float(pts[i, 0]), end_seconds=float(pts[i, 1]),
                                   score=scores.get(i)) for i in chosen],
                      candidate_count=candidate_count, eligible_count=int(eligible.sum()),
                      fallback=fallback, query_tokens=int(tokens), query_truncated=tokens > 77,
                      provenance=provenance, selection_seconds=time.perf_counter()-started)
        return result


def serve(backend, source, sink, schema=SCHEMA):
    """One request/response per line; stdout contains only this protocol."""
    for line in iter(lambda: source.readline(MAX_MESSAGE + 1), ''):
        request_id = None
        if len(line.encode()) > MAX_MESSAGE or not line.endswith('\n'):
            raise ValueError('Oversized or incomplete protocol message')
        try:
            message = decode_json(line)
            keys(message, 'schema id request arguments')
            if (type(message['schema']) is not int or message['schema'] != schema
                    or type(message['id']) is not int or message['id'] < 0):
                raise ValueError('Invalid protocol schema/id')
            request_id = message['id']
            request = Request.from_json(message['request'])
            result = backend.retrieve(request, message['arguments'])
            response = dict(schema=schema, id=request_id, result=result, error=None)
        except Exception as exc:
            response = dict(schema=schema, id=request_id, result=None,
                            error={'type': type(exc).__name__, 'message': str(exc)})
        sink.write(json.dumps(response, allow_nan=False) + '\n')
        sink.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adaptive', action='store_true')
    for name in ('data', 'index', 'encoder-config', 'checkpoint'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    protocol = sys.stdout
    # Upstream startup logging must not corrupt JSON stdout.
    with contextlib.redirect_stdout(sys.stderr):
        encoder = r.SurgicalEncoder(args.encoder_config, args.checkpoint, 'cpu')
        backend_class, schema = RetrievalBackend, SCHEMA
        if args.adaptive:
            from .adaptive_tools import AdaptiveBackend
            backend_class, schema = AdaptiveBackend, 2
        backend = backend_class(args.data, args.index, encoder)
        protocol.write(json.dumps({'schema': schema, 'ready': True}) + '\n')
        protocol.flush()
        serve(backend, sys.stdin, protocol, schema)


if __name__ == '__main__':
    main()
