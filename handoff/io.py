"""Portable files and the boundary between annotations and inference."""
from dataclasses import asdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path

from vlm_reasoning.agent_tools import Request

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ['id', 'video', 'question', 'timestamp_start', 'timestamp_end']


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def assets(path):
    # Keep the executable's venv symlink. Resolving it can select system Python.
    return {key: (path.absolute().parent / Path(value).expanduser()).absolute()
            for key, value in read(path).items()}


def export_request(data, track, split, qid, output):
    import pyarrow.parquet as pq
    path = data / 'data' / track / f'{split}.parquet'
    dtype = pq.read_schema(path).field('id').type
    import pyarrow as pa
    key = int(qid) if pa.types.is_integer(dtype) else qid
    rows = pq.read_table(path, columns=COLUMNS, filters=[('id', '=', key)]).to_pylist()
    if len(rows) != 1:
        raise ValueError(f'Expected one row for {qid}, found {len(rows)}')
    save(output, asdict(Request.from_row(dict(rows[0], track=track))))


def baseline_row(q):
    def clock(seconds):
        hours, rem = divmod(Decimal(str(seconds)), 3600)
        minutes, sec = divmod(rem, 60)
        whole, dot, fraction = format(sec, 'f').partition('.')
        return f'{int(hours):02}:{int(minutes):02}:{whole.zfill(2)}{dot}{fraction}'
    return dict(id=q.question_id, video=q.video, question=q.question, track=q.track,
                timestamp_start=clock(q.start), timestamp_end=clock(q.end))


def check_hash(path, digest):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            raise ValueError(f'SHA-256 mismatch for {path}')


def profile(name):
    return read(ROOT / 'configs' / f'{name}.json')
