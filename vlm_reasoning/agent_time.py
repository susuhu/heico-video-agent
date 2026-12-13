"""M2 typed arithmetic. Baseline timestamp parsing/formatting is unchanged."""
import hashlib
import math
import re
from dataclasses import dataclass


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError('Expected finite nonnegative seconds')
    return float(value)


@dataclass(frozen=True)
class TimeValue:
    kind: str
    seconds: float

    def __post_init__(self):
        if self.kind not in ('timestamp', 'duration'):
            raise ValueError('Expected timestamp or duration')
        number(self.seconds)


def parse_time(text, kind='timestamp'):
    if not isinstance(text, str) or not re.fullmatch(r'[0-9]{2}:[0-5][0-9]:[0-5][0-9]', text):
        raise ValueError('Expected HH:MM:SS (00–99 hours)')
    h, m, s = map(int, text.split(':'))
    return TimeValue(kind, h * 3600 + m * 60 + s)


CLOCK_LITERAL = re.compile(r'(?<!\d)\d{2}:[0-5]\d:[0-5]\d(?!\d)')
_CLOCK_WITH_FRACTION = re.compile(CLOCK_LITERAL.pattern + r'(\.\d+)?')


def numeric_question(question, *, fractional=False):
    """Convert clock literals to absolute seconds, preserving all other wording."""
    if fractional:
        def replace(match):
            return f"{int(parse_time(match[0][:8]).seconds)}{match[1] or ''} seconds"
        return _CLOCK_WITH_FRACTION.sub(replace, question)
    return CLOCK_LITERAL.sub(lambda m: f'{int(parse_time(m[0]).seconds)} seconds', question)


def seconds_text(text):
    """Use seconds for both literal values and requested time formats sent to Qwen."""
    text = re.sub(r'\b(?:the format\s+)?hh:mm:ss(?:\s+format)?\b', 'seconds', text, flags=re.IGNORECASE)
    return numeric_question(text)


_CLOCK_FORMAT = re.compile(r'\b(?:the format\s+)?hh:mm:ss(?:\s+format)?\b', re.I)
_SECONDS_VALUE = re.compile(r'([0-9]+(?:\.[0-9]+)?)\s*(?:s|seconds?)?', re.I)


def temporal_answer_kind(question):
    """Use the public requested format, independently of clocks in the question."""
    if not _CLOCK_FORMAT.search(question):
        return None
    if re.search(r'\b(?:how long|how much time|total duration|total time|duration of)\b', question, re.I):
        return 'duration'
    return 'timestamp'


def timestamp_list_requested(question, kind):
    return kind == 'timestamp' and bool(re.search(r'\bcomma\b', question, re.I))


def temporal_seconds_grammar(question):
    """Raw numeric text for the existing benchmark serializer; no answer labels needed."""
    kind = temporal_answer_kind(question)
    if kind is None:
        return None
    number = r'[0-9]+(\.[0-9]+)?'
    pattern = number
    if timestamp_list_requested(question, kind):
        pattern += '(, ?' + number + ')*'
    return dict(regex=pattern, sha256=hashlib.sha256(pattern.encode()).hexdigest())


def seconds_question(question):
    kind = temporal_answer_kind(question)
    units = 'elapsed seconds' if kind == 'duration' else 'absolute video seconds'
    return _CLOCK_FORMAT.sub(units, numeric_question(question, fractional=True))


def benchmark_answer(question, answer):
    """Convert only a complete temporal answer. Keep failures available to the scorer."""
    kind = temporal_answer_kind(question)
    if kind is None:
        return answer, 'non_temporal'
    fields = [field.strip() for field in answer.split(',')]
    if len(fields) > 1 and not timestamp_list_requested(question, kind):
        return answer, 'invalid'
    if all(CLOCK_LITERAL.fullmatch(field) for field in fields):
        return answer, 'clock_passthrough'
    converted = []
    for field in fields:
        match = _SECONDS_VALUE.fullmatch(field)
        if not match:
            return answer, 'invalid'
        try:
            converted.append(format_time(TimeValue(kind, float(match[1]))))
        except ValueError:
            return answer, 'invalid'
    return ', '.join(converted), 'converted_' + kind


def seconds_number(seconds):
    """Render the stored seconds exactly, omitting a redundant decimal for integers."""
    stamp = float(seconds)
    return str(int(stamp)) if stamp.is_integer() else repr(stamp)


def format_time(value):
    """Nearest second, ties to even, as in baseline labels; never clip/wrap."""
    if not isinstance(value, TimeValue):
        raise ValueError('Formatting requires a typed value')
    seconds = round(number(value.seconds))
    if seconds >= 100 * 3600:
        raise ValueError('Time exceeds two-digit hours')
    return f'{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}'


def time_math(operation, left, right=None):
    if not isinstance(left, TimeValue) or (right is not None and not isinstance(right, TimeValue)):
        raise ValueError('Arithmetic requires typed values')
    if operation == 'format' and right is None:
        return format_time(left)
    if right is None:
        raise ValueError('Binary arithmetic requires two values')
    if operation == 'subtract' and left.kind == right.kind:
        return TimeValue('duration', left.seconds - right.seconds)
    if operation in ('add', 'subtract') and right.kind == 'duration':
        sign = 1 if operation == 'add' else -1
        return TimeValue(left.kind, left.seconds + sign * right.seconds)
    raise ValueError('Unsupported operation or incompatible timestamp/duration kinds')
