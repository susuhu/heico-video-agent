"""Timestamp-aware sampling of local HEICO video frames."""
from bisect import bisect_left, bisect_right
from functools import lru_cache


@lru_cache(maxsize=1)
def window_reader(path):
    """Keep one loose video open for consecutive timestamp-window requests."""
    import decord
    return decord.VideoReader(str(path), num_threads=2)


def read_images(reader, indices, max_side=448):
    """Decode original frames; retrieval supplies its own preprocessing when max_side=None."""
    from PIL import Image
    images = [Image.fromarray(reader[int(i)].asnumpy()) for i in indices]
    if max_side is not None:
        for image in images:
            image.thumbnail((max_side, max_side))
    return images


def load_frames(source, count, start=None, end=None, indices=None):
    import decord
    reader = (window_reader(source) if start is not None
              else decord.VideoReader(str(source), num_threads=2))
    if not len(reader):
        raise ValueError(f'Empty video: {source}')
    if count < 1:
        raise ValueError('Frame count must be positive')
    if indices is not None:
        indices = list(indices)
        if (not indices or len(indices) > count or indices != sorted(set(indices))
                or any(type(i) is not int or not 0 <= i < len(reader) for i in indices)):
            raise ValueError('Invalid explicit frame indices')
        if start is None or end is None or not 0 <= start <= end:
            raise ValueError('Explicit indices require a valid video window')
        pts = reader.get_frame_timestamp(indices)
        if start == end:
            if len(indices) != 1 or not float(pts[0][0]) <= start < float(pts[0][1]):
                raise ValueError('Selected frame is not displayed at the requested time')
        elif any(not start <= float(t) <= end for t in pts[:, 0]):
            raise ValueError('Selected frame outside the permitted window')
    elif start is None:
        n = min(count, len(reader))
        indices = [int(i * len(reader) / (n + 1)) for i in range(1, n + 1)]
    else:
        if end is None or not 0 <= start <= end:
            raise ValueError(f'Invalid video window: {start}, {end}')
        if start >= float(reader.get_frame_timestamp(len(reader) - 1)[1]):
            raise ValueError(f'Window starts after video ends: {start}')
        def timestamp(i):
            return float(reader.get_frame_timestamp(i)[0])
        if start == end:
            # Select the frame displayed at the requested time, including VFR video.
            indices = [max(0, bisect_right(range(len(reader)), start, key=timestamp) - 1)]
        else:
            first = bisect_left(range(len(reader)), start, key=timestamp)
            stop = bisect_right(range(len(reader)), end, key=timestamp)
            if first == stop:
                raise ValueError(f'No frame timestamps in window: {start}, {end}')
            n = min(count, stop - first)
            indices = ([first] if n == 1 else
                       [first + i * (stop - first - 1) // (n - 1) for i in range(n)])
    timestamps = reader.get_frame_timestamp(indices)[:, 0].tolist()
    images = read_images(reader, indices)
    return images, indices, timestamps
