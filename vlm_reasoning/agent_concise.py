"""Question-first visual inputs and bounded inspection decisions for the default agent."""
from dataclasses import dataclass

from .agent_time import CLOCK_LITERAL, parse_time, seconds_text
from .agent_tools import bounded_text, frame_ids, keys
from .agent_worker import strict_json


@dataclass(frozen=True)
class VisualPrompt:
    before_images: str
    after_images: str


def question_instants(question):
    literals = CLOCK_LITERAL.findall(question)
    return {literal: parse_time(literal).seconds for literal in literals}


def search_windows(request, samples, *, seconds_only=True):
    """Offer the whole request, each gap between samples and literal target instants."""
    windows = {'full': [request.start, request.end]}
    points = sorted({request.start, request.end, *(t for t in samples if request.start <= t <= request.end)})
    for index, (start, end) in enumerate(zip(points, points[1:]), 1):
        if [start, end] != windows['full']:
            windows[f'gap{index}'] = [start, end]
    for literal, target in question_instants(request.question).items():
        if request.start <= target <= request.end:
            label = f'{target:g}s' if seconds_only else literal
            windows[label] = [target, target]
    return windows


def evidence_text(request, frames, previous_ids, current_ids, claims, needs, *, seconds_only=True):
    """Render runtime evidence. Clock-formatted text is retained only for v1 trace verification."""
    lines = [request.question]
    earlier_only = set(previous_ids).difference(current_ids)
    if earlier_only:
        times = [str(round(frames[i]['seconds'], 3)) for i in sorted(earlier_only)]
        lines.append('Previously shown (absolute s): ' + ', '.join(times))
    shown = sorted(set(previous_ids).union(current_ids))
    for literal, target in question_instants(request.question).items():
        if shown:
            closest = min(shown, key=lambda i: abs(frames[i]['seconds'] - target))
            label = f'{target:g} s' if seconds_only else f'{literal} ({target:g} s)'
            lines.append(f"Asked {label}. Closest image {closest} at {frames[closest]['seconds']} s.")
    for claim in claims:
        refs = ', '.join(f"{i} at {frames[i]['seconds']} s" for i in claim['frame_ids'])
        lines.append(f"Prior claim [{refs}]: {claim['text']}")
    for need in needs:
        lines.append('Open question: ' + need)
    context = '\n'.join(lines)
    return seconds_text(context) if seconds_only else context


FINAL = '''Answer the question in its requested format. Check earlier claims against the images.
Return one JSON object. Ordinary answers use {"kind":"text","text":"answer"}.
For event times use kind="timestamps" with a seconds list in chronological order.
For a duration use kind="duration" with intervals_seconds (disjoint chronological pairs).
Use absolute video seconds for times and endpoints.'''


FINAL_INSTRUCTIONS = {
    'count': 'Return the count as a whole number in the text field.',
    'percentage': 'Return the percentage with a % sign in the text field.',
    'classes': 'Put the requested class names in the text field.',
    'yes_no': 'Put yes or no in the text field.',
    'single_timestamp': 'Return one event time in the seconds list, in absolute video seconds.',
    'timestamp_list': 'Put the event times in the seconds list in chronological order. Use absolute video seconds.',
    'duration': 'Give disjoint intervals in chronological order as start/end pairs in intervals_seconds. '
                'Use absolute video seconds.',
    'fallback': FINAL,
}


WINDOW_PROMPT = 'no_window_legend'


def visual_prompt(context, windows, *, final=False, contract=None, window_prompt=WINDOW_PROMPT):
    if final:
        return VisualPrompt(context, FINAL_INSTRUCTIONS[contract.shape] if contract else FINAL)
    lines = []
    if windows:
        if window_prompt == 'listed':  # Reconstruct the exact inputs of archived traces.
            lo, hi = windows['full']
            lines.append(f'Full window: full [{lo}, {hi}] s.')
            gaps = [(name, end) for name, (_, end) in windows.items() if name.startswith('gap')]
            if gaps:
                lines.append('Sample gaps in seconds: ' + str(lo) + ''.join(
                    f' [{name}] {round(end, 3)}' for name, end in gaps))
        elif window_prompt == 'indexed':  # Archived v3.2 inspection text.
            choice = 'Use "full" for the whole window.'
            if 'gap1' in windows:
                choice += f' Use "gapN" for the Nth gap in time order (gap1 ends at {windows["gap1"][1]} s).'
            lines.append(choice)
        elif window_prompt != WINDOW_PROMPT:
            raise ValueError(f'Unknown inspection window prompt: {window_prompt}')
        targets = [name for name in windows if name != 'full' and not name.startswith('gap')]
        if targets:
            lines.append('Question instants: ' + ', '.join(targets))
        lines.append('Would another search help? Return {"look_for":"visual evidence needed","window":"choice"} '
                     'or {"finish":true}.')
    else:
        lines.append('Search budget reached. Return {"finish":true}.')
    lines.append('On finish you may add "uncertain" with the remaining doubt. '
                 'For a useful new finding, add "finding" with text and a frame_ids list citing these images.')
    return VisualPrompt(context, '\n'.join(lines))


def parse_decision(raw, shown_ids, windows):
    """Normalize the model decision for the existing evidence, trace and retrieval machinery."""
    value = strict_json(bounded_text(raw, 16384))
    if not isinstance(value, dict):
        raise ValueError('Expected one inspection object')
    observations = []
    if 'finding' in value:
        finding = value.pop('finding')
        keys(finding, 'text frame_ids')
        cited = finding['frame_ids']
        if not isinstance(cited, list) or not all(type(i) is int for i in cited):
            raise ValueError('Expected a list of native frame IDs')
        ids = frame_ids(sorted(cited))
        if not ids or not set(ids) <= set(shown_ids):
            raise ValueError('Finding must cite current images')
        bounded_text(finding['text'], 240)
        observations.append(dict(text=finding['text'], frame_ids=ids))
    if 'finish' in value:
        needs = [bounded_text(value.pop('uncertain'), 160)] if 'uncertain' in value else []
        keys(value, 'finish')
        if value['finish'] is not True:
            raise ValueError('Expected finish=true')
        action = dict(type='finish')
    else:
        keys(value, 'look_for window')
        query = bounded_text(value['look_for'], 160)
        window = bounded_text(value['window'], 32)
        if window not in windows:
            raise ValueError('Choose an available search window')
        needs = [query]
        action = dict(type='retrieve', query=query, interval_seconds=windows[window])
    return dict(observations=observations, unresolved_needs=needs, action=action)
