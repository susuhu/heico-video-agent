"""Question-bound control messages, typed operands and evidence validation for adaptive-v1."""

import hashlib
import json
import re

from .adaptive_tools import check_action
from .agent_concise import VisualPrompt, question_instants
from .agent_grammar import _object
from .agent_time import TimeValue, format_time, seconds_text, time_math
from .agent_tools import bounded_text, frame_ids, interval, keys
from .agent_worker import strict_json


ROLES = ('point', 'identity', 'first', 'last', 'departure', 'duration', 'coverage', 'visual', 'order')
OBS_ROLES = (
    'point',
    'comparison',
    'before',
    'present',
    'absent',
    'returned',
    'after',
    'coverage',
    'feature',
    'onset',
    'end',
    'anchor',
    'instance',
)
QUALIFIERS = re.compile(
    r'\b(first|last|same|also appear|(?:3|three)(?: consecutive)? frames?|'
    r'(?:3|three) seconds?|whole video|all prior|do not count|between|'
    r'afterwards|before|after|chronological order|at once|co-occur)\b',
    re.I,
)


def compact(value):
    return json.dumps(value, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def bindings(request):
    return {
        f'T{i}': dict(literal=literal, seconds=t)
        for i, (literal, t) in enumerate(question_instants(request.question).items(), 1)
    }


def qualifiers(request):
    return list(dict.fromkeys(m[0].lower() for m in QUALIFIERS.finditer(request.question)))


def question_context(request):
    return dict(
        question=seconds_text(request.question),
        bindings=bindings(request),
        track=request.track,
        window_seconds=[request.start, request.end],
        explicit_clauses=qualifiers(request),
        original_clock_format=bool(re.search('hh:mm:ss', request.question, re.I)),
    )


# These are evidence tests, never a router from question wording to a retrieval tool.
TESTS = (*ROLES, 'recognition', 'count', 'absence', 'before', 'after', 'retrieval', 'cooccurrence')
CONTRACT = 'semantic-planning-2'


def literal_operands(request):
    """Bind question clocks once, including interval endpoints and explicit relative offsets."""
    known = bindings(request)
    clock = r'(\d{2}:[0-5]\d:[0-5]\d)'
    q = request.question
    by_literal = {v['literal']: k for k, v in known.items()}
    uses = {}
    for left, right in re.findall(r'(?:between|from)\s+' + clock + r'\s+(?:and|to|until)\s+' + clock, q, re.I):
        uses[left], uses[right] = 'start', 'end'
    offsets = {}
    for duration, direction, stamp in re.findall(clock + r'\s+(after|before)\s+' + clock, q, re.I):
        offsets[duration] = ('offset_' + direction.lower(), by_literal[stamp])
    values = []
    for key, v in known.items():
        literal = v['literal']
        use = uses.get(literal, 'point')
        if literal in offsets:
            use, base = offsets[literal]
            op = dict(binding=key, kind='duration', use=use, base=base)
        elif (re.search(r'(?:for|lasting|duration of|at least)\s+' + literal, q, re.I)
              or re.search(literal + r'\s+(before|after)\b', q, re.I)):
            op = dict(binding=key, kind='duration', use='length')
        else:
            op = dict(binding=key, kind='timestamp', use=use)
        values.append(op)
    return values


def operand_label(op, known):
    literal = known[op['binding']]['literal']
    if 'base' in op:
        direction = op['use'].removeprefix('offset_')
        return f"{literal} {direction} {known[op['base']]['literal']}"
    return literal


def regions(request, *, original_times=False):
    lo, hi = request.start, request.end
    out = {'window': [lo, hi], 'window start': [lo, lo], 'window end': [hi, hi]}
    known = bindings(request)
    endpoints = {}
    for op in literal_operands(request):
        try:
            value = resolve_operand(op, known, request)
        except ValueError:
            continue  # Preserve the unresolved obligation; never dispatch an illegal point.
        if value.kind != 'timestamp':
            continue
        t = value.seconds
        name = operand_label(op, known) if original_times else f'{t:g}s'
        out[name] = [t, t]
        if lo < t:
            out['before ' + name] = [lo, t]
        if t < hi:
            out['after ' + name] = [t, hi]
        endpoints[op['use']] = t
    if 'start' in endpoints and 'end' in endpoints and endpoints['start'] <= endpoints['end']:
        out['named interval'] = [endpoints['start'], endpoints['end']]
    return out


# Explicit wording supplies obligations for structural checking. Qwen can add more,
# combine evidence and select any legal tool for each of them.
def explicit_tests(question):
    patterns = {
        'first': r'\bfirst\b|\b1st\b',
        'last': r'\blast\b',
        'identity': r'\balso appear|\bsame (?:object|instance|loop|sponge|clip|needle)',
        'departure': r'\bleave.{0,120}\breturn\b',
        'coverage': r'in %|percentage|whole video|how many separate times',
        'count': r'\bhow many\b(?! of the frames)|\bnumber of\b',
        'retrieval': r'\bretrieval of this object|\bretrieved|\bremoved',
        'before': r'\bbefore\b',
        'after': r'\bafter(?:wards)?\b',
        'duration': r'\btotal (?:time|duration)|\bhow long',
        'cooccurrence': r'\bco-occur|\bat once',
        'absence': r'\babsent|\bnot visible|\bnever visible',
    }
    return [role for role, pattern in patterns.items() if re.search(pattern, question, re.I)]


TOOLS = (
    'point retrieves one displayed frame at a supplied instant. uniform samples a region evenly. '
    'aks ranks images on a 2-fps index: write a short visible feature as query. '
    'native reads consecutive ORIGINAL frames from start/end of the region or an inspected frame ID, '
    'forward/backward. A retrieval-grid step is not a native frame. Choose a named region '
    'or an absolute [start,end] span inside the window. Never invent an unknown event time.'
)


def planner_context(request):
    context = question_context(request)
    # The planner selects already-resolved regions. Binding IDs stay in execution state.
    del context['bindings']
    return context


def plan_prompt(request, budget):
    return (
        compact(planner_context(request)) + '\nRegions ' + compact(regions(request)) + '\n' + TOOLS
        + '\nEvidence tests ' + ', '.join(TESTS)
        + '\nPlan only the next inspection. For each visual need give test, target (the observable), '
        'anchor (the event it depends on, empty if independent), and next (actions to take NOW, '
        'empty for later needs). Use short phrases. No IDs, clock arithmetic or source quotations. '
        'A missing event anchor is a visual search target. Locate it before searching on either side. '
        'For a named-time comparison inspect both views. For count or absence distinguish observing '
        'one example from covering the requested scope. For first/last seek a boundary. '
        'Choose point region, or region and quota for uniform/aks/native. Add query for aks or anchor '
        'and direction for native. Count distinct instances, include exclusions and preserve order. One useful action may suffice. Max four actions total, '
        + str(budget.get('packet_quota', 64)) + ' new frames. Return needs and search_if (what remains unknown).'
    )


def inspect_prompt(request, requirements, history, needs, actions, checks, gaps, budget):
    context = dict(
        **question_context(request), regions=regions(request), requirements=requirements,
        previous_judgments=history, open_needs=needs, structural_checks=checks, actions_and_returns=actions,
        largest_unsampled_spans=gaps, budget=budget,
    )
    return VisualPrompt(
        compact(context),
        TOOLS + '\nCompare these images with the question and preceding observations. Use the supplied '
        'requirement ID when citing or proposing another action. Allowed observation roles: ' + ', '.join(OBS_ROLES) + '. '
        'Each observation has rid,role,cited_frame_ids,visible_feature,visibility (clear/occluded/unclear), '
        'assessment (supports/contradicts/unclear). Updates have rid,status (supported/open),need. '
        'Each new action includes rid,objective,tool,region and the tool-specific fields. Record uncertainty '
        'and cited native IDs. For relative order, cite the anchor event (role anchor) and the before/after '
        'state. For retrieval cite the identified object first and the later removal (role returned). '
        'For identity compare both views in one comparison. For first/last cite present and the earlier/'
        'later boundary. For departure cite before, consecutive absent, returned. Use distinct coverage '
        'and instance observations for inventory. For duration pair onset and end. Report hypotheses '
        'separately. Update needs, then choose a new region/tool/quota that resolves a remaining gap. '
        'FINISH only if all obligations have clear support. Answer with observations,hypotheses,'
        'requirement_updates,decision,actions,reason.',
    )


def array(item, limit, minimum=0):
    return dict(type='array', items=item, minItems=minimum, maxItems=limit)


def enum(values):
    return dict(enum=list(values))


def action_choices(stage, ids, request, *, tagged=False, rids=(), minimum=0, quota=None, original_times=False):
    string = {'type': 'string'}
    catalog = regions(request, original_times=original_times) if request else {'window': [0, 1], 'window start': [0, 0]}
    endpoint = {'type': 'number'}
    if original_times:
        named = [k for k, (lo, hi) in catalog.items() if lo == hi and not k.startswith('window')]
        if named:
            endpoint = {'anyOf': [endpoint, enum(named)]}
    actions = []
    for tool in ('point', 'aks', 'uniform', 'native'):
        props = dict(tool={'const': tool})
        if tagged and stage == 'inspect':
            props.update(rid={'enum': list(rids)} if rids else string, objective=string)
        names = [k for k, (lo, hi) in catalog.items() if (lo == hi) == (tool == 'point')]
        windows = [enum(names)] if names else []
        if tool != 'point' or stage == 'inspect':
            windows.append(array(endpoint, 2, 2))
        if not windows:
            continue
        props['region'] = windows[0] if len(windows) == 1 else {'anyOf': windows}
        if tool != 'point':
            props['quota'] = {'type': 'integer', 'minimum': 1, 'maximum': quota or (64 if stage == 'plan' else 32)}
        if tool == 'aks':
            props.update(query=string)
        if tool == 'native':
            props.update(anchor=enum(['start', 'end', *ids]), direction=enum(('forward', 'backward')))
        actions.append(_object(props))
    return array({'anyOf': actions}, 4, minimum)


def output_grammar(stage, ids=(), rids=(), request=None):
    string = {'type': 'string'}
    rid = enum(rids) if rids else string
    choices = action_choices(stage, ids, request, tagged=True, rids=rids)
    if stage == 'plan':
        need = _object(dict(test=enum(TESTS), target=string, anchor=string, next=choices))
        obj = _object(dict(needs=array(need, 8, 1), search_if=string))
    else:
        obs = _object(dict(rid=rid, role=enum(OBS_ROLES), cited_frame_ids=array(enum(ids), min(16,len(ids)), 1),
                           visible_feature=string, visibility=enum(('clear','occluded','unclear')),
                           assessment=enum(('supports','contradicts','unclear'))))
        update = _object(dict(rid=rid, status=enum(('supported','open')), need=string))
        obj = _object(dict(observations=array(obs,12), hypotheses=array(string,6),
                           requirement_updates=array(update,8), decision=enum(('SEARCH','FINISH')),
                           actions=choices, reason=string))
    schema = compact(obj)
    options = dict(any_whitespace=False, separators=[',', ':'])
    return dict(stage=stage, schema=schema, compile_options=options,
                sha256=hashlib.sha256(compact([schema, options]).encode()).hexdigest())


def normalize_action(proposed, request, rid, objective, maximum, shown=(), *, original_times=False):
    a = dict(proposed)
    region = a.get('region')
    if isinstance(region, str):
        catalog = regions(request, original_times=original_times)
        if region not in catalog:
            raise ValueError('Unknown region')
        a['region'] = catalog[region]
    elif a.get('tool') == 'point' and not shown:
        raise ValueError('Initial point must refer to a supplied instant')
    elif original_times and isinstance(region, list) and any(isinstance(t, str) for t in region):
        catalog = regions(request, original_times=True)
        endpoints = []
        for t in region:
            if isinstance(t, str):
                if t not in catalog or t.startswith('window') or catalog[t][0] != catalog[t][1]:
                    raise ValueError('Unknown named endpoint')
                t = catalog[t][0]
            endpoints.append(t)
        a['region'] = endpoints
    if a.get('tool') == 'point':
        if 'quota' in a:
            raise ValueError('Point quota is owned by the executor')
        a['quota'] = 1
    a.update(rid=rid, objective=bounded_text(objective, 16384).strip()[:512])
    check_action(a, request)
    if a['quota'] > maximum:
        raise ValueError('Action exceeds packet quota')
    if a['tool'] == 'native' and a['anchor'] not in ('start','end') and a['anchor'] not in shown:
        raise ValueError('Native anchor has not been inspected')
    return a


def strings(values):
    if not isinstance(values, list):
        raise ValueError('Expected list of strings')
    for value in values:
        bounded_text(value, 1024)


def resolve_operand(op, known, request):
    use = op['use']
    offset = use in ('offset_before', 'offset_after')
    keys(op, 'binding kind use base' if offset else 'binding kind use')
    kinds = {
        'point': 'timestamp',
        'start': 'timestamp',
        'end': 'timestamp',
        'length': 'duration',
        'offset_after': 'duration',
        'offset_before': 'duration',
        'ambiguous': 'ambiguous',
    }
    if op['binding'] not in known or use not in kinds or kinds[use] != op['kind']:
        raise ValueError('Unknown literal binding, use or type')
    if use == 'ambiguous':
        return None
    value = TimeValue(op['kind'], known[op['binding']]['seconds'])
    if offset:
        if op['base'] not in known or op['base'] == op['binding']:
            raise ValueError('Missing timestamp base for offset')
        base = TimeValue('timestamp', known[op['base']]['seconds'])
        if not request.start <= base.seconds <= request.end:
            raise ValueError('Offset base outside window')
        value = time_math('add' if use == 'offset_after' else 'subtract', base, value)
    if value.kind == 'timestamp' and not request.start <= value.seconds <= request.end:
        raise ValueError('Timestamp outside window')
    return value


def plan_schema_error(p, request):
    from jsonschema import Draft202012Validator
    schema = json.loads(output_grammar('plan', request=request)['schema'])
    problem = next(Draft202012Validator(schema).iter_errors(p), None)
    return f'Planner schema at {list(problem.absolute_path)}: {problem.message[:240]}' if problem else None


def parse_plan(raw, request):
    """Compile semantic needs independently of the requested next packet."""
    p = strict_json(raw)
    error = plan_schema_error(p, request)
    if error:
        raise ValueError(error)
    requirements, actions, rejected = [], [], []
    operands = literal_operands(request)
    named = bindings(request)
    bounded_text(p['search_if'], 2048)

    def requirement(test, target, anchor, source, ops, origin):
        rid = f'R{len(requirements) + 1}'
        requirements.append(dict(id=rid, role=test, source=source, operands=ops, evidence=target,
                                 anchor=anchor, follow_up=p['search_if'], origin=origin))
        return rid

    for need in p['needs']:
        target = bounded_text(need['target'], 4096).strip()
        anchor = need['anchor'].strip()
        if anchor.casefold() in ('none', 'n/a', 'independent', 'not applicable'):
            anchor = ''
        if len(anchor) > 1024:
            raise ValueError('Event anchor description too long')
        test = need['test']
        source = request.question if test in ('departure','duration') else target
        scope = []
        rid = requirement(test, target, anchor, source, scope, 'model')
        for proposal in need['next']:
            try:
                a = normalize_action(proposal, request, rid, target, 64)
                if len(actions) >= 4 or sum(x['quota'] for x in actions) + a['quota'] > 64:
                    raise ValueError('Initial packet exceeds action or frame allowance')
                actions.append(a)
                for op in operands:
                    if op['use'] == 'point' and a['tool'] == 'point' and named[op['binding']]['seconds'] == a['region'][0]:
                        if op not in scope:
                            scope.append(op)
            except (TypeError, KeyError, ValueError) as exc:
                rejected.append(dict(rid=rid, proposed=proposal, reason=str(exc)))
        if test == 'identity' or len(p['needs']) == 1:
            scope[:] = operands.copy()
    # Track explicitly excluded classes without requiring verbatim question spans.
    exclusions = re.findall(r'\b(?:do not count|exclude|excluding)\s+(?:the\s+)?([\w-]+)', request.question, re.I)
    described = ' '.join(r['evidence'] + ' ' + r['anchor'] for r in requirements).lower()
    missing_exclusions = [x for x in exclusions if not re.search(
        r'\b(?:except|exclude\w*|omit\w*|ignore\w*|excluding|non[- ]|other than|without|do not count)\s*'
        + re.escape(x.lower().rstrip('s')) + r's?\b', described)]
    roles = {r['role'] for r in requirements}
    missing = [test for test in explicit_tests(request.question) if test not in roles]
    for test in missing:
        ops = operands.copy() if test in ('identity','retrieval','duration') else []
        requirement(test, request.question, '', request.question, ops, 'question safeguard')
    if missing_exclusions and 'count' not in missing:
        requirement('count', 'Count instances while excluding ' + ', '.join(missing_exclusions),
                    '', request.question, [], 'question safeguard')
    for r in requirements:
        if r['role'] == 'count':
            r['excluded_classes'] = exclusions
    assigned = [op for r in requirements for op in r['operands']]
    unassigned = [op for op in operands if op not in assigned]
    if unassigned:
        requirement('visual', 'Verify the clock scope of the original question', '', request.question,
                    unassigned, 'question safeguard')
    status = ('partially executable' if rejected else 'executable') if actions else (
        'no executable proposal' if rejected else 'no proposal')
    return dict(task=request.question, requirements=requirements, initial_actions=actions,
                search_if=[p['search_if']], planner_contract=CONTRACT,
                diagnostics=dict(schema_valid=True, action_status=status, model_needs=len(p['needs']), missing_explicit_tests=missing,
                                 unassigned_clocks=unassigned, missing_exclusions=missing_exclusions, rejected_actions=rejected,
                                 executable_actions=len(actions)))


def elapsed_spans(request, spans):
    """Closed absolute endpoints; adjacent spans share zero elapsed duration."""
    total, previous = TimeValue('duration', 0), None
    for span in spans:
        start, end = interval(span)
        if not request.start <= start <= end <= request.end or previous is not None and start < previous:
            raise ValueError('Overlapping, unordered or out-of-window span')
        duration = time_math('subtract', TimeValue('timestamp', end), TimeValue('timestamp', start))
        total = time_math('add', total, duration)
        previous = end
    return dict(seconds=total.seconds, clock=format_time(total))


def parse_inspection(raw, request, requirements, shown):
    p = strict_json(raw)
    keys(p, 'observations hypotheses requirement_updates decision actions reason')
    ids = {r['id'] for r in requirements}
    if p['decision'] not in ('SEARCH', 'FINISH'):
        raise ValueError('Unknown decision')
    bounded_text(p['reason'], 1024)
    strings(p['hypotheses'])
    if not isinstance(p['observations'], list) or not isinstance(p['requirement_updates'], list):
        raise ValueError('Expected observation and update lists')
    for o in p['observations']:
        keys(o, 'rid role cited_frame_ids visible_feature visibility assessment')
        cited = o['cited_frame_ids']
        if not isinstance(cited, list) or not cited or len(set(cited)) != len(cited):
            raise ValueError('Invalid citations')
        frame_ids(sorted(cited))
        if (
            o['rid'] not in ids
            or o['role'] not in OBS_ROLES
            or not set(cited) <= set(shown)
            or o['visibility'] not in ('clear', 'occluded', 'unclear')
            or o['assessment'] not in ('supports', 'contradicts', 'unclear')
        ):
            raise ValueError('Invalid observation or citation outside presented images')
        bounded_text(o['visible_feature'], 1024)
    seen = set()
    for u in p['requirement_updates']:
        keys(u, 'rid status need')
        if (
            u['rid'] not in ids
            or u['rid'] in seen
            or u['status'] not in ('supported', 'open')
            or not isinstance(u['need'], str)
            or u['status'] == 'open'
            and not u['need'].strip()
        ):
            raise ValueError('Invalid requirement update')
        seen.add(u['rid'])
    if not isinstance(p['actions'], list) or len(p['actions']) > 4:
        raise ValueError('Expected at most four follow-up actions')
    normalized, rejected = [], []
    for item in p['actions']:
        try:
            a = dict(item)
            rid, objective = a.pop('rid'), a.pop('objective')
            if rid not in ids:
                raise ValueError('Follow-up references an unknown requirement')
            a = normalize_action(a, request, rid, objective, 32, shown)
            if sum(x['quota'] for x in normalized) + a['quota'] > 32:
                raise ValueError('Follow-up exceeds packet quota')
            normalized.append(a)
        except (TypeError, KeyError, ValueError) as exc:
            rejected.append(dict(proposed=item, reason=str(exc)))
    p['actions'] = normalized
    p['rejected_actions'] = rejected
    return p


def verify_requirement(request, req, observations, frames, representative, update):
    """Structural predicates over attributed judgments. None of these identifies an object."""
    cited = {i for o in observations for i in o['cited_frame_ids']}
    roles = {
        k: sorted({i for o in observations if o['role'] == k for i in o['cited_frame_ids']})
        for k in OBS_ROLES
    }
    checks = dict(
        citations=bool(cited) and cited <= frames.keys(),
        clear_support=bool(observations)
        and all(o['visibility'] == 'clear' and o['assessment'] == 'supports' for o in observations),
        model_update=bool(update and update['status'] == 'supported' and not update['need'].strip()),
    )
    detail = {}
    known = bindings(request)
    scope = dict(start=request.start, end=request.end)
    for op in req['operands']:
        try:
            value = resolve_operand(op, known, request)
        except ValueError:
            value = None
        if value is None:
            checks[op['binding']] = False
        elif op['use'] in scope:
            scope[op['use']] = value.seconds
        elif value.kind == 'timestamp':
            t = value.seconds
            checks[op['binding']] = any(frames[i]['seconds'] <= t < frames[i]['end_seconds'] for i in cited)
    if any(op['use'] in scope for op in req['operands']):
        checks['scoped_citations'] = bool(cited) and all(
            scope['start'] <= frames[i]['seconds'] <= scope['end'] for i in cited
        )
    phrase, role = req['source'].lower(), req['role']
    # The original question is retained as provenance on safeguards. Its other clauses
    # have their own needs and citations.
    wording = phrase if 'origin' not in req else ''
    if role == 'identity' or re.search(r'\bsame\b|also appear', wording):
        points = [known[op['binding']]['seconds'] for op in req['operands'] if op['use'] == 'point']
        checks['both_sided_comparison'] = any(
            o['role'] == 'comparison' and len(set(o['cited_frame_ids'])) >= 2
            and all(
                any(frames[i]['seconds'] <= t < frames[i]['end_seconds'] for i in o['cited_frame_ids'])
                for t in points
            )
            for o in observations
        )
    for boundary, side in (('first', 'before'), ('last', 'after')):
        if role == boundary or re.search(r'\b' + boundary + r'\b', wording):
            checks[boundary + '_bracket'] = any(
                (j < i if side == 'before' else j > i) for j in roles[side] for i in roles['present']
            )
    if role == 'departure' or re.search(r'leave|re-enter|then return', wording):
        absent = roles['absent']
        minimum = re.search(r'(\d+|three)\s+(?:consecutive\s+)?frames?', phrase)
        n = (3 if minimum[1] == 'three' else int(minimum[1])) if minimum else 1
        checks['witnessed_departure'] = any(
            any(b < i for b in roles['before'])
            and set(range(i, i + n)) <= set(absent)
            and any(r >= i + n for r in roles['returned'])
            for i in absent
        )
        duration = re.search(r'(\d+) seconds?', phrase)
        if duration:
            # Only a continuous sequence of absent display intervals establishes elapsed coverage.
            checks['elapsed_absence'] = any(
                frames[j]['end_seconds'] - frames[i]['seconds'] >= int(duration[1])
                and all(
                    k in absent and (k == i or frames[k - 1]['end_seconds'] >= frames[k]['seconds'])
                    for k in range(i, j + 1)
                )
                for i in absent
                for j in absent
                if 0 <= j - i < len(absent)
            )
    if role == 'coverage' or re.search(r'whole video|how many separate times|%|percentage', wording):
        checks['representative_sample'] = len(set(roles['coverage']) & representative) >= 2
    if role == 'order':
        checks['ordered_views'] = len(cited) >= 2
    if req.get('anchor'):
        checks['event_anchor'] = bool(roles['anchor'])
    if role in ('before', 'after'):
        checks['relative_order'] = any(
            (view < anchor if role == 'before' else view > anchor)
            for anchor in roles['anchor'] for view in roles[role]
        )
    if role == 'retrieval':
        starts = roles['point'] + roles['present'] + roles['before'] + roles['anchor']
        target_times = [known[op['binding']]['seconds'] for op in req['operands'] if op['use'] == 'point']
        checks['later_removal'] = any(
            i < j and all(frames[i]['seconds'] <= t < frames[i]['end_seconds'] for t in target_times)
            for i in starts for j in roles['returned']
        )
    if role == 'absence':
        checks['observed_absence'] = bool(roles['absent'])
    if role == 'recognition':
        checks['object_feature'] = bool(roles['feature'] or roles['present'] or roles['point'])
    if role == 'count':
        checks['instances_or_clear_absence'] = bool(roles['instance'] or roles['absent'])
        for label in req.get('excluded_classes', []):
            checks['excluded_' + label] = not any(
                re.match(r'^(?:a |the |an )?' + re.escape(label.lower().rstrip('s')) + r's?\b',
                         o['visible_feature'].lower().strip())
                for o in observations if o['role'] == 'instance'
            )
        if not any(op['use'] == 'point' for op in req['operands']) or 'all prior' in request.question.lower():
            checks['count_scope'] = len(set(roles['coverage']) & representative) >= 2
    if role == 'cooccurrence':
        checks['same_frame'] = any(
            a['visible_feature'] != b['visible_feature'] and set(a['cited_frame_ids']) & set(b['cited_frame_ids'])
            for i,a in enumerate(observations) for b in observations[i+1:]
        )
    for op in req['operands']:
        if op['use'] != 'length':
            continue
        clock = known[op['binding']]
        offset = re.search(re.escape(clock['literal']) + r'\s+(before|after)\b', request.question, re.I)
        if offset:
            direction = offset[1].lower()
            def aligned(a, b):
                try:
                    target = time_math('add' if direction == 'after' else 'subtract',
                                       TimeValue('timestamp', frames[a]['seconds']),
                                       TimeValue('duration', clock['seconds']))
                except ValueError:
                    return False
                return frames[b]['seconds'] <= target.seconds < frames[b]['end_seconds']
            checks['offset_from_event'] = any(aligned(a,b) for a in roles['anchor']
                                               for b in roles[direction] + roles['point'])
    if role == 'duration':
        endpoints = list(zip(roles['onset'], roles['end']))
        checks['paired_endpoints'] = bool(endpoints) and len(roles['onset']) == len(roles['end'])
        if checks['paired_endpoints']:
            try:
                detail['elapsed'] = elapsed_spans(
                    request, [[frames[a]['seconds'], frames[b]['seconds']] for a, b in endpoints]
                )
            except ValueError:
                checks['paired_endpoints'] = False
    return dict(
        status='model-supported' if all(checks.values()) else 'open',
        checks={k: 'pass' if v else 'fail' for k, v in checks.items()},
        **detail,
    )
