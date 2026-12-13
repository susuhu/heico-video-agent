"""The approved question-local planner and observer wire contract."""
import hashlib
import re

from jsonschema import Draft202012Validator

from . import adaptive_contract as c
from .agent_concise import VisualPrompt
from .agent_grammar import _object
from .agent_time import CLOCK_LITERAL, seconds_number, seconds_question, seconds_text
from .agent_worker import strict_json

CONTRACT = 'explicit-search-finish-v1'
RETRIEVAL_CLARITY = 'retrieval-clarity-v1'
SEMANTIC_TOOLS = 'semantic-tools-v1'
SEMANTIC_SECONDS = 'semantic-tools-seconds-v1'
ORIGINAL_TIME = 'semantic-tools-original-time-v1'
SEMANTIC_PROFILES = (SEMANTIC_TOOLS, SEMANTIC_SECONDS, ORIGINAL_TIME)
PROMPT_PROFILES = (RETRIEVAL_CLARITY, *SEMANTIC_PROFILES)
ALL_SECONDS = 'provisional-qa-all-seconds-v1'
PLAN = 'Plan the first retrieval. In evidence_needed, say what you need to see to answer the question. Request those views in actions.'
OBSERVE = ('Describe relevant visible evidence in observations. For each observation, write what you saw in seen '
           'and cite the shown frame IDs in frames. If no view is informative, leave observations empty.')
FINISH = 'Choose FINISH if the cited evidence answers the question and explain why in justification.'
SEARCH = 'Otherwise choose SEARCH, say what is missing in missing, and request the next views in actions.'
TERMINAL = 'No further retrieval is available. ' + FINISH + ' Otherwise choose SEARCH and say what is missing in missing.'


def header(q, *, prompt_profile=None):
    if prompt_profile == ORIGINAL_TIME:
        return q.question + f'\nVideo interval {seconds_number(q.start)}–{seconds_number(q.end)}s.'
    known = c.bindings(q)
    numeric = prompt_profile in (SEMANTIC_SECONDS, ALL_SECONDS)
    stamps, durations, offsets = [], [], []
    for op in c.literal_operands(q):
        v = known[op['binding']]
        target = durations if op['kind'] == 'duration' else stamps
        target.append(seconds_number(v['seconds']) + 's' if numeric else f"{v['literal']} = {v['seconds']:g}s")
        if numeric and op['use'] in ('offset_after', 'offset_before'):
            try:
                instant = c.resolve_operand(op, known, q)
            except ValueError:
                continue  # The executor also omits an out-of-window derived instant.
            offsets.append(seconds_number(instant.seconds) + 's')
    text = q.question + f'\nVideo interval {q.start:g}–{q.end:g}s.'
    if numeric:
        question = seconds_question(q.question) if prompt_profile == ALL_SECONDS else seconds_text(q.question)
        text = question + f'\nVideo interval {seconds_number(q.start)}–{seconds_number(q.end)}s.'
        stamps = list(dict.fromkeys(stamps + offsets))
        durations = list(dict.fromkeys(durations))
    for label, values in [('Named times', stamps), ('Durations', durations)]:
        if values:
            text += f" {label}: {', '.join(values)}."
    return text


def semantic_tool_descriptions(inspecting, *, original_times=False):
    binding = 'the timestamp as written in the question' if original_times else 'its bound seconds string'
    point = ('point(region) returns the native frame displayed at one known instant. '
             f'For a named-time comparison, request one point per time using {binding}.')
    anchor = '''the region's "start" or "end"'''
    if inspecting:
        point = (f'point(region, objective) returns the native frame displayed at one known instant per call, using {binding} for a named time. '
                 'For a point action, provide a short objective describing what you want to check at that instant.')
        anchor += ', or a currently displayed integer frame ID inside it'
    return '\n'.join((
        point,
        'uniform(region, quota) samples evenly across eligible native frame indices. Use it for broad temporal coverage of an interval or the whole question window.',
        'aks(region, quota, query) ranks candidate frames by how well they match query, a short visual description. Use it to find visual evidence when its time is unknown.',
        (f'native(region, quota, anchor, direction) reads consecutive frames near a localized event, starting at {anchor} '
         'and moving "forward" or "backward" within the region. The anchor counts first, previously displayed frames '
         'count toward quota, and reading outward at an edge returns only the anchor.'),
        'Interval tools require start < end and a positive integer quota. uniform and aks skip acquired and pending frames.',
    ))


def tool_menu(q, quota, inspecting, *, prompt_profile=None):
    tools = 'point shows one instant. uniform samples an interval evenly. aks ranks frames by a visual query. '
    original_times = prompt_profile == ORIGINAL_TIME
    if prompt_profile in SEMANTIC_PROFILES:
        tools = semantic_tool_descriptions(inspecting, original_times=original_times)
    elif inspecting and prompt_profile == RETRIEVAL_CLARITY:
        tools += ('native reads consecutive frames within the region. The anchor ("start", "end", or a currently '
                  'displayed frame ID in the region) counts as the first frame. Set direction to "forward" for later '
                  'frames or "backward" for earlier frames. Reading outward from a region edge returns only the anchor. '
                  'Previously displayed frames can be returned and count toward quota.')
    else:
        tools += 'native reads consecutive frames forward or backward from a region edge'
        tools += ' or a shown frame inside the region.' if inspecting else '.'
    region = 'Use window or [start,end] in absolute seconds for an interval; window start or window end for an instant.'
    choices = c.regions(q, original_times=original_times)
    if any(k.startswith(('before ', 'after ')) for k in choices):
        region += (' You can also use a named time as an endpoint, or use "before <time>" or "after <time>".'
                   if original_times else ' Named instants also allow before Ns and after Ns within the video interval.')
    if 'named interval' in choices:
        region += ' named interval spans the supplied endpoints.'
    if inspecting:
        region += ' A point can also use [t,t].'
    allowance = f'Choose 1–4 actions, up to {quota} new frames total.'
    if prompt_profile in PROMPT_PROFILES:
        allowance = ('Choose 1–4 actions, one retrieval tool call per action. One call may request multiple frames. '
                     'For uniform, aks or native, quota is the maximum number of frames requested by that call. '
                     'A point has no quota field and counts as one frame toward the total allowance. '
                     f'Request at most {quota} frames in total.')
    return '\n'.join((tools, region, allowance))


def plan_prompt(q, budget, *, prompt_profile=None):
    return '\n'.join([header(q, prompt_profile=prompt_profile), PLAN,
                      tool_menu(q, budget['packet_quota'], False, prompt_profile=prompt_profile)])


def receipts(records, shown, *, prompt_profile=None):
    result = []
    numeric = prompt_profile in (SEMANTIC_SECONDS, ORIGINAL_TIME, ALL_SECONDS)
    render = seconds_number if numeric else '{:g}'.format
    for record in records:
        tool = record['proposed']['tool']
        ids = [i for i in record['frame_ids'] if i in shown]
        if numeric:
            lo, hi = record['proposed']['region']
            requested = (f'requested {render(lo)}s' if tool == 'point'
                         else f'requested region {render(lo)}–{render(hi)}s')
            raw_region = record.get('requested_region')
            spelling = raw_region if isinstance(raw_region, str) else c.compact(raw_region)
            named_request = prompt_profile == ORIGINAL_TIME and CLOCK_LITERAL.search(spelling)
            if named_request:
                requested = ('requested ' if tool == 'point' else 'requested region ') + spelling
        if not ids:
            entry = f'{tool} supplied no displayed frames'
            result.append(f'{entry} ({requested})' if numeric else entry)
            continue
        span = (shown[min(ids)]['seconds'], shown[max(ids)]['seconds'])
        if tool == 'point':
            entry = f'point at {render(span[0])}s'
            if numeric and (lo != span[0] or named_request):
                entry = f'point {requested}, displayed frame starts at {render(span[0])}s'
        elif len(ids) == 1:
            entry = f'{tool}, 1 frame at {render(span[0])}s'
        else:
            entry = f'{tool}, {len(ids)} frames spanning {render(span[0])}–{render(span[1])}s'
        if numeric and tool != 'point' and (span != (lo, hi) or named_request):
            entry += f' ({requested})'
        if len(ids) < record['requested']:
            entry += f" ({record['requested']} requested)"
        result.append(entry)
    return '; '.join(result) + '.'


def inspect_prompt(q, goal, missing, observations, frames, records, *, can_search, quota, feedback='', shown=None):
    lines = [header(q)]
    if missing:
        lines.append('Open question: ' + missing)
    elif goal:
        lines.append('Retrieval goal: ' + goal)
    if observations:
        lines.append('Earlier observations:')
        for o in observations:
            cites = ', '.join(f"{i} @ {frames[i]['seconds']}s" for i in o['frames'])
            lines.append(f"[{cites}] {o['seen']}")
    lines.append('Lookup: ' + receipts(records, frames if shown is None else {i:frames[i] for i in shown}))
    if feedback:
        lines.append('Finish check: ' + feedback)
    decision = FINISH + ' ' + SEARCH if can_search else TERMINAL
    after = [OBSERVE, decision]
    if can_search:
        after.append(tool_menu(q, quota, True))
    return VisualPrompt('\n'.join(lines), '\n'.join(after))


def prose(limit):
    # The parser and grammar use the same English free-text rule. This is lexical validity only.
    return dict(type='string', pattern=r'^[^A-Za-z]*[A-Za-z][\s\S]*$', maxLength=limit)


def schema(stage, q, ids=(), *, can_search=True, quota=32, prompt_profile=None):
    if stage == 'plan':
        return _object(dict(evidence_needed=prose(2048), actions=c.action_choices(
            stage, ids, q, minimum=1, original_times=prompt_profile == ORIGINAL_TIME)))
    item = _object(dict(seen=prose(1024), frames=c.array(c.enum(ids), min(16, len(ids)), 1)))
    observations = c.array(item, 10)
    search = dict(observations=observations, decision={'const':'SEARCH'}, missing=prose(1024))
    if can_search:
        search['actions'] = c.action_choices(stage, ids, q, minimum=1, quota=quota)
    finish = dict(observations=observations, decision={'const':'FINISH'}, justification=prose(1024))
    return {'anyOf': [_object(search), _object(finish)]}


def grammar(stage, q, ids, **options):
    body = c.compact(schema(stage, q, ids, **options))
    flags = dict(any_whitespace=False, separators=[',', ':'])
    return dict(stage=stage, schema=body, compile_options=flags,
                sha256=hashlib.sha256(c.compact([body, flags]).encode()).hexdigest())


def checked(obj, spec):
    err = next(Draft202012Validator(spec).iter_errors(obj), None)
    if err:
        raise ValueError(err.message[:240])
    return obj


def actions(items, spec, q, objective, quota, ids, *, prompt_profile=None, requested_regions=None):
    checked(items, dict(spec, items={}))
    accepted, rejected = [], []
    for item in items:
        try:
            checked(item, spec['items'])
            a = c.normalize_action(item, q, 'question', objective, quota, ids, original_times=prompt_profile == ORIGINAL_TIME)
            if sum(x['quota'] for x in accepted) + a['quota'] > quota:
                raise ValueError('Combined actions exceed the packet allowance')
            accepted.append(a)
            if requested_regions is not None:
                requested_regions.append(item['region'])
        except (ValueError, TypeError, KeyError) as exc:
            rejected.append(dict(proposed=item, reason=str(exc)))
    return accepted, rejected


def parse_plan(raw, q, *, prompt_profile=None):
    p = strict_json(raw)
    spec = schema('plan', q, prompt_profile=prompt_profile)
    checked(p, dict(spec, properties=dict(evidence_needed={}, actions={})))
    aim = p['evidence_needed']
    error = None
    try:
        checked(aim, spec['properties']['evidence_needed'])
    except ValueError as exc:
        aim, error = '', str(exc)
    source = {'requested_regions': []} if prompt_profile == ORIGINAL_TIME else {}
    accepted, rejected = actions(p['actions'], spec['properties']['actions'], q, aim or q.question, 64, (),
                                 prompt_profile=prompt_profile, **source)
    return dict(**source, evidence_needed=aim.strip(), initial_actions=accepted, planner_contract=CONTRACT,
                diagnostics=dict(schema_valid=Draft202012Validator(spec).is_valid(p), brief_error=error,
                                 rejected_actions=rejected, executable_actions=len(accepted)))


def parse_inspection(raw, q, ids, options):
    p = strict_json(raw)
    branches = schema('inspect', q, ids, **options)['anyOf']
    if not isinstance(p, dict):
        raise ValueError('Expected inspection object')
    item_spec = branches[0]['properties']['observations']
    obs, rejected = [], []
    if 'observations' not in p:
        raise ValueError('Missing observations field')
    try:
        items = checked(p['observations'], dict(item_spec, items={}))
    except ValueError as exc:
        items = []
        rejected.append(dict(proposed=p['observations'], reason=str(exc)))
    for item in items:
        try:
            checked(item, item_spec['items'])
            obs.append(dict(seen=item['seen'].strip(), frames=list(dict.fromkeys(item['frames']))))
        except ValueError as exc:
            rejected.append(dict(proposed=item, reason=str(exc)))
    requested = p.get('decision')
    decision = requested
    accepted, bad_actions, reason, error = [], [], '', None
    try:
        spec = next((b for b in branches if b['properties']['decision']['const'] == requested), None)
        if spec is None:
            raise ValueError('Unknown decision')
        props = dict(spec['properties'], observations={})
        if 'actions' in props:
            props['actions'] = {}
        checked(p, dict(spec, properties=props))
        reason = p['missing' if requested == 'SEARCH' else 'justification'].strip()
        if 'actions' in props:
            accepted, bad_actions = actions(p['actions'], spec['properties']['actions'], q, reason, options['quota'], ids)
    except (ValueError, TypeError, KeyError) as exc:
        decision, error = 'INVALID', str(exc)
    missing_justification = (requested == 'FINISH' and decision == 'INVALID'
                             and set(p) <= {'observations','decision','justification'})
    return dict(observations=obs, rejected_observations=rejected, decision=decision, requested_decision=requested,
                missing_justification=missing_justification,
                reason=reason, justification=reason if decision=='FINISH' else None,
                actions=accepted, rejected_actions=bad_actions, decision_error=error)


def add_observation(history, observation):
    if not any(o['seen']==observation['seen'] and set(o['frames'])==set(observation['frames']) for o in history):
        history.append(observation)


def finish_gaps(q, history, frames, response=None):
    """Necessary physical evidence only. Qwen owns the semantics and its FINISH justification."""
    ids = sorted({i for o in history for i in o['frames']})
    gaps = []
    if response and response['missing_justification']:
        gaps.append('The FINISH decision needs a justification.')
    if response and response['rejected_observations']:
        gaps.append('An observation lacks usable text or valid displayed frame IDs.')
    if not ids:
        return gaps + ['No visible observation cites a displayed frame.']
    return gaps + physical_gaps(q, ids, frames)


def physical_gaps(q, ids, frames, *, original_times=False):
    gaps = []
    def contains(i, t):
        return frames[i]['seconds'] <= t < frames[i]['end_seconds']
    known = c.bindings(q)
    for op in c.literal_operands(q):
        if op['use'] in ('start','end','length'):
            continue
        try:
            value = c.resolve_operand(op, known, q)
        except ValueError:
            gaps.append('The named time is outside the available interval.')
            continue
        if value and value.kind == 'timestamp' and not any(contains(i, value.seconds) for i in ids):
            label = c.operand_label(op, known) if original_times else f'{value.seconds:g}s'
            gaps.append(f'The view at {label} has no cited observation.')
    roles = c.explicit_tests(q.question)
    if len(ids) == 1:
        i = ids[0]
        if 'first' in roles and not contains(i, q.start):
            gaps.append('No earlier view is cited for the boundary.')
        if 'last' in roles and not contains(i, q.end):
            gaps.append('No later view is cited for the boundary.')
        if 'coverage' in roles and not (contains(i, q.start) and contains(i, q.end)):
            gaps.append('Only one instant is cited for the interval.')
    departure = 'departure' in roles or re.search(r'leave.+re-enter', q.question, re.I)
    if departure:
        # Check the opportunity to observe a departure. A run of images cannot prove absence.
        m = re.search(r'(\d+)\s+(?:consecutive\s+)?frames?', q.question, re.I)
        n = int(m[1]) if m else 1
        secs = re.search(r'(\d+)\s+seconds?', q.question, re.I)
        needed = int(secs[1]) if secs else 0
        run = []
        found = False
        for i in sorted(frames):
            if i <= ids[0] or i >= ids[-1]:
                continue
            if run and (i != run[-1] + 1 or frames[run[-1]]['end_seconds'] < frames[i]['seconds']):
                run = []
            run.append(i)
            if len(run) >= n and frames[i]['end_seconds'] - frames[run[0]]['seconds'] >= needed:
                found = True
                break
        if not found:
            gaps.append('The cited views do not bracket the required consecutive frames.')
    return gaps


def displayed_gaps(q, frames, *, prompt_profile=None):
    if not frames:
        return ['No frame was displayed for provisional QA.']
    return [gap.replace('has no cited observation', 'was not displayed')
               .replace('is cited', 'was displayed').replace('The cited views', 'The displayed views')
            for gap in physical_gaps(q, sorted(frames), frames, original_times=prompt_profile == ORIGINAL_TIME)]
