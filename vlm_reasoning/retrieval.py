"""Offline surgical frame indexing and AKS selection; Qwen consumes the saved manifest."""
import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .video import read_images, window_reader

SCHEMA = 1
AKS_REVISION = 'b0b8a58fedf1d05d78151e2969cecde60e83721d'
REQUEST_KEYS = ('video', 'track', 'question', 'timestamp_start', 'timestamp_end')


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fingerprint(path):
    path = Path(path).resolve()
    stat = path.stat()
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def request(row):
    """Only these fields may enter retrieval; no labels or reference answers."""
    return {key: row[key] for key in REQUEST_KEYS}


def publish(path, writer):
    """Atomically publish a new file, without overwriting another process's result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.retrieval-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def publish_json(path, value):
    publish(path, lambda stream: stream.write(json.dumps(value, allow_nan=False).encode()))


def normalized(features):
    features = np.asarray(features, dtype=np.float32)
    norms = np.linalg.norm(features, axis=-1, keepdims=True)
    if features.ndim != 2 or not np.isfinite(features).all() or np.any(norms <= 0):
        raise ValueError('Expected finite, nonzero embedding rows')
    return features / norms


def preprocessing_spec(transform):
    # Function repr() contains a process-specific address, which would invalidate caches.
    return [(f'{step.__module__}.{step.__qualname__}' if hasattr(step, '__qualname__')
             else repr(step)) for step in transform.transforms]


def timeline(reader):
    pts = np.asarray(reader.get_frame_timestamp(list(range(len(reader)))), dtype=np.float64)
    if (pts.shape != (len(reader), 2) or not len(pts) or not np.isfinite(pts).all()
            or np.any(np.diff(pts[:, 0]) < 0) or np.any(pts[:, 1] <= pts[:, 0])):
        raise ValueError('Invalid decoder timeline')
    return pts


def candidate_indices(pts, fps):
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('Candidate FPS must be finite and positive')
    grid = np.arange(pts[0, 0], pts[-1, 1], 1 / fps)
    indices = np.searchsorted(pts[:, 0], grid, side='right') - 1
    # Include the final native frame, and remove repeats for low/VFR source rates.
    return np.unique(np.r_[indices, len(pts) - 1]).astype(np.int64)


def aks_indices(scores, budget, threshold=0.8, max_depth=5):
    """AKS adaptive binary bins on min-max scores, with exact integer budget allocation.

    Follows the upstream top-B mean minus bin mean stopping criterion. Unlike the
    reference, handles flat scores, short bins and arbitrary budgets without NaNs
    or dropped slots. Equal scores prefer earlier candidates deterministically.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if (scores.ndim != 1 or not np.isfinite(scores).all() or budget < 1
            or not 0 <= threshold <= 1 or not 0 <= max_depth <= 20):
        raise ValueError('Invalid AKS scores or settings')
    budget = min(budget, len(scores))
    if not budget:
        return []
    spread = np.ptp(scores)
    values = (scores - scores.min()) / spread if spread > 0 else np.zeros_like(scores)

    def visit(lo, hi, quota, depth):
        order = np.argsort(-values[lo:hi], kind='stable') + lo
        probe = order[:min(budget, hi - lo)]
        contrast = values[probe].mean() - values[lo:hi].mean()
        if hi - lo <= quota or quota == 1 or depth >= max_depth or contrast > threshold:
            return order[:quota].tolist()
        mid = (lo + hi) // 2
        left = min((quota + 1) // 2, mid - lo)
        right = min(quota - left, hi - mid)
        left = quota - right
        return visit(lo, mid, left, depth + 1) + visit(mid, hi, right, depth + 1)

    return sorted(visit(0, len(scores), budget, 0))


def select_evidence(pts, candidates, scores, start, end, budget, mode,
                    threshold=0.8, max_depth=5, radius=2.0, neighborhood_frames=8):
    """Pure selection on native timestamps; scores must already be window-filtered."""
    candidates = np.asarray(candidates, dtype=np.int64)
    if not 0 <= start <= end or budget < 1:
        raise ValueError('Invalid selection window or frame budget')
    first = int(np.searchsorted(pts[:, 0], start, side='left'))
    stop = int(np.searchsorted(pts[:, 0], end, side='right'))
    if start == end:
        i = int(np.searchsorted(pts[:, 0], start, side='right') - 1)
        if i < 0 or not pts[i, 0] <= start < pts[i, 1]:
            raise ValueError('Point outside video')
        return [i], [], 'point'
    if first == stop:
        raise ValueError('No native frame timestamps in window')
    if not len(candidates):
        count = min(budget, stop - first)
        ids = np.linspace(first, stop - 1, count, dtype=int).tolist()
        return ids, [], 'empty_candidate_grid'
    if (mode not in ('aks', 'aks_neighborhood') or neighborhood_frames < 1
            or not math.isfinite(radius) or radius <= 0 or len(scores) != len(candidates)
            or np.any(candidates < first) or np.any(candidates >= stop)):
        raise ValueError('Invalid retrieval selection parameters')
    count = budget if mode == 'aks' else max(1, budget // neighborhood_frames)
    anchor_positions = aks_indices(scores, count, threshold, max_depth)
    anchors = candidates[anchor_positions].tolist()
    selected = set(anchors)
    if mode == 'aks_neighborhood':
        per_anchor = min(neighborhood_frames, budget)
        for anchor in anchors:
            center = pts[anchor, 0]
            lo, hi = max(start, center - radius), min(end, center + radius)
            targets = np.linspace(lo, hi, per_anchor)
            lower = max(first, int(np.searchsorted(pts[:, 0], lo)))
            upper = min(stop, int(np.searchsorted(pts[:, 0], hi, side='right')))
            neighbors = np.clip(np.searchsorted(pts[:, 0], targets), lower, upper - 1)
            # Keep anchors even when an even-sized grid has no center point.
            ranked = sorted(set(neighbors.tolist()) - {anchor},
                            key=lambda i: (abs(pts[i, 0] - center), i))
            selected.update(ranked[:per_anchor - 1])
        # Overlap/boundaries can leave free slots; fill from AKS keyframes.
        for position in aks_indices(scores, budget, threshold, max_depth):
            if len(selected) >= budget:
                break
            selected.add(int(candidates[position]))
    return sorted(selected), anchors, None


class SurgicalEncoder:
    """Optional upstream SurgVLP dependency, loaded only by offline commands."""

    def __init__(self, config_path, checkpoint, device):
        import torch
        import surgvlp
        from mmengine.config import Config
        from surgvlp.codes.models import build_algorithm
        from surgvlp.surgvlp import _transform, _INPUT_RES

        config = Config.fromfile(str(config_path))['config']['model_config']
        # Upstream load() omits map_location; published weights contain CUDA storages.
        # Reuse its architecture/transform while making CPU and nondefault GPU loading work.
        self.model = build_algorithm(config)
        self.model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        self.model.to(device).eval()
        self.preprocess = _transform(_INPUT_RES[config['type']])
        self.device = device
        # Reuse the tokenizer already loaded by the upstream BERT backbone.
        self.tokenizer = self.model.backbone_text.tokenizer
        source = Path(surgvlp.__file__).parent
        source_hash = hashlib.sha256()
        for path in sorted(source.rglob('*.py')):
            source_hash.update(str(path.relative_to(source)).encode())
            source_hash.update(path.read_bytes())
        self.provenance = dict(
            model_type=config['type'], checkpoint_sha256=sha256(checkpoint),
            config_sha256=sha256(config_path), surgvlp_source_sha256=source_hash.hexdigest(),
            preprocessing=preprocessing_spec(self.preprocess), text_max_length=77,
            tokenizer_sha256=hashlib.sha256(json.dumps(
                self.tokenizer.get_vocab(), sort_keys=True).encode()).hexdigest(),
            versions={p: version(p) for p in ('torch', 'torchvision', 'transformers', 'numpy', 'decord')},
        )
        self.torch = torch

    def images(self, images):
        with self.torch.inference_mode():
            batch = self.torch.stack([self.preprocess(image) for image in images]).to(self.device)
            features = self.model(batch, None, mode='video')['img_emb']
            return normalized(features.float().cpu().numpy())

    def text(self, question):
        length = len(self.tokenizer(question)['input_ids'])
        tokens = self.tokenizer(question, return_tensors='pt', padding='max_length',
                                truncation=True, max_length=77).to(self.device)
        with self.torch.inference_mode():
            features = self.model(None, tokens, mode='text')['text_emb']
            return normalized(features.float().cpu().numpy())[0], length


def index_path(root, video):
    return Path(root) / (hashlib.sha256(video.encode()).hexdigest() + '.npz')


def load_index(path):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data['metadata']))
        pts, indices, features = data['pts'], data['indices'], data['features']
    if (metadata.get('schema') != SCHEMA or len(indices) != len(features)
            or indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
            or not len(indices) or np.any(np.diff(indices) <= 0)
            or indices[0] < 0 or indices[-1] >= len(pts)
            or pts.ndim != 2 or pts.shape[1] != 2 or not np.isfinite(pts).all()
            or np.any(np.diff(pts[:, 0]) < 0) or np.any(pts[:, 1] <= pts[:, 0])):
        raise ValueError(f'Invalid retrieval index: {path}')
    return metadata, pts, indices, normalized(features)


def build_index(root, video, output, encoder, fps, batch_size):
    source = root / 'videos' / video
    path = index_path(output, video)
    expected = dict(schema=SCHEMA, video=fingerprint(source), encoder=encoder.provenance,
                    candidate_fps=fps, grid_policy='displayed-frame-plus-last-v1')
    if path.exists():
        metadata, _, _, _ = load_index(path)
        if any(metadata.get(k) != v for k, v in expected.items()):
            raise ValueError(f'Index configuration changed; use a new index directory: {path}')
        print(f'Cached {video}', flush=True)
        return
    start = time.perf_counter()
    reader = window_reader(source)
    pts = timeline(reader)
    indices = candidate_indices(pts, fps)
    features = []
    for offset in range(0, len(indices), batch_size):
        images = read_images(reader, indices[offset:offset + batch_size], max_side=None)
        features.append(encoder.images(images))
    if fingerprint(source) != expected['video']:
        raise ValueError(f'Video changed during indexing: {source}')
    metadata = dict(expected, index_seconds=time.perf_counter() - start,
                    batch_size=batch_size, device=str(getattr(encoder, 'device', 'unknown')))
    publish(path, lambda stream: np.savez(stream, metadata=json.dumps(metadata), pts=pts,
                                         indices=indices, features=np.concatenate(features)))
    print(f'Indexed {video}: {len(indices)} candidates', flush=True)


def make_selections(args, rows, encoder):
    from .heico import seconds
    videos, selections = {}, {}
    cached_video, cached = None, None
    candidate_fps = None
    for row in rows:
        row = dict(id=str(row['id']), **request(row))
        video = row['video']
        if video != cached_video:
            path = index_path(args.index, video)
            cached = load_index(path)
            metadata, _, _, _ = cached
            if metadata['encoder'] != encoder.provenance or metadata['video'] != fingerprint(args.data / 'videos' / video):
                raise ValueError(f'Encoder or video differs from index: {path}')
            if candidate_fps is not None and metadata['candidate_fps'] != candidate_fps:
                raise ValueError('Mixed candidate FPS; use one consistently built index directory')
            candidate_fps = metadata['candidate_fps']
            videos[video] = dict(metadata, index_sha256=sha256(path), index_path=str(path.resolve()))
            cached_video = video
        metadata, pts, ids, features = cached
        start = time.perf_counter()
        begin, end = seconds(row['timestamp_start']), seconds(row['timestamp_end'])
        eligible = (pts[ids, 0] >= begin) & (pts[ids, 0] <= end)
        candidates = ids[eligible]
        embedding, text_tokens = encoder.text(row['question'])
        scores = features[eligible] @ embedding
        chosen, anchors, fallback = select_evidence(
            pts, candidates, scores, begin, end, args.frames, args.selection,
            args.aks_threshold, args.aks_depth, args.neighborhood_radius, args.neighborhood_frames)
        selections[row['id']] = dict(
            request=request(row), frame_indices=chosen, frame_timestamps_seconds=pts[chosen, 0].tolist(),
            anchor_indices=anchors,
            anchor_scores=[float(scores[np.searchsorted(candidates, i)]) for i in anchors],
            candidate_count=len(candidates), fallback=fallback,
            selection_seconds=time.perf_counter() - start,
            query_tokens=text_tokens, query_truncated=text_tokens > 77,
        )
        print(f'Selected {row["id"]}: {len(chosen)} frames', flush=True)
    config = dict(selection=args.selection, frames=args.frames, aks_threshold=args.aks_threshold,
                  aks_depth=args.aks_depth, neighborhood_radius=args.neighborhood_radius,
                  neighborhood_frames=args.neighborhood_frames, aks_reference=AKS_REVISION,
                  policy_version='aks-balanced-v1', encoder=encoder.provenance,
                  split=args.split, tracks=args.tracks, candidate_fps=candidate_fps,
                  device=str(getattr(encoder, 'device', 'unknown')))
    return dict(schema=SCHEMA, config=config, videos=videos, selections=selections)


def load_manifest(path, rows, root, frames):
    """Validate before loading Qwen; a superset manifest can serve multiple shards."""
    from .heico import seconds
    data = json.loads(Path(path).read_text())
    if data.get('schema') != SCHEMA or data['config']['frames'] != frames:
        raise ValueError('Selection manifest schema/frame budget differs')
    if data['config']['selection'] not in ('aks', 'aks_neighborhood'):
        raise ValueError('Unknown selection manifest policy')
    for video in {row['video'] for row in rows if row['track'] != 'frame'}:
        if data['videos'][video]['video'] != fingerprint(root / 'videos' / video):
            raise ValueError(f'Selection manifest video changed: {video}')
    for row in rows:
        if row['track'] == 'frame':
            continue
        selected = data['selections'].get(str(row['id']))
        if selected is None or selected['request'] != request(row):
            raise ValueError(f'Selection manifest question mismatch: {row["id"]}')
        ids, pts = selected['frame_indices'], selected['frame_timestamps_seconds']
        if (not ids or len(ids) > frames or len(ids) != len(pts) or ids != sorted(set(ids))
                or any(type(i) is not int or i < 0 for i in ids)
                or not all(math.isfinite(t) for t in pts) or pts != sorted(pts)):
            raise ValueError(f'Invalid selected frames: {row["id"]}')
        start, end = seconds(row['timestamp_start']), seconds(row['timestamp_end'])
        if start != end and any(not start <= t <= end for t in pts):
            raise ValueError(f'Selected timestamps outside question window: {row["id"]}')
    return data


def parse_args(argv=None):
    from .heico import STORAGE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('index', 'select'))
    parser.add_argument('--data', type=Path, default=STORAGE / 'data_heico-focus')
    parser.add_argument('--tracks', nargs='+', choices=('segment', 'procedure'), default=['segment', 'procedure'])
    parser.add_argument('--split', choices=('train', 'test'), default='test')
    parser.add_argument('--question-ids', type=Path)
    parser.add_argument('--limit', type=int, default=0, help='Smoke run: first N questions per track')
    parser.add_argument('--encoder-config', type=Path, required=True, help='Upstream tests/config_peskavlp.py')
    parser.add_argument('--checkpoint', type=Path, required=True, help='Local PeskaVLP.pth')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--index', type=Path, required=True, help='Reusable per-video NPZ directory')
    parser.add_argument('--candidate-fps', type=float, default=2.0, help='Index mode only')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--output', type=Path, help='Select mode: new selection manifest JSON')
    parser.add_argument('--selection', choices=('aks', 'aks_neighborhood'), default='aks')
    parser.add_argument('--frames', type=int, default=64)
    parser.add_argument('--aks-threshold', type=float, default=0.8)
    parser.add_argument('--aks-depth', type=int, default=5)
    parser.add_argument('--neighborhood-radius', type=float, default=2.0, help='Seconds on each side')
    parser.add_argument('--neighborhood-frames', type=int, default=8)
    args = parser.parse_args(argv)
    if (args.limit < 0 or min(args.batch_size, args.frames, args.neighborhood_frames) < 1
            or not math.isfinite(args.candidate_fps) or args.candidate_fps <= 0
            or not math.isfinite(args.neighborhood_radius) or args.neighborhood_radius <= 0
            or not 0 <= args.aks_threshold <= 1 or not 0 <= args.aks_depth <= 20):
        parser.error('Invalid retrieval settings')
    if args.mode == 'select' and args.output is None:
        parser.error('select requires --output')
    if args.output is not None and (args.mode != 'select' or args.output.exists()):
        parser.error('--output must be a new file and is only used with select')
    return args


def main(argv=None):
    from .heico import read_rows, select_questions
    args = parse_args(argv)
    rows = read_rows(args.data, args.tracks, args.split, args.limit)
    if args.question_ids:
        rows = select_questions(rows, args.question_ids)
    encoder = SurgicalEncoder(args.encoder_config, args.checkpoint, args.device)
    if args.mode == 'index':
        for video in sorted({row['video'] for row in rows}):
            build_index(args.data, video, args.index, encoder, args.candidate_fps, args.batch_size)
    else:
        publish_json(args.output, make_selections(args, rows, encoder))


if __name__ == '__main__':
    main()
