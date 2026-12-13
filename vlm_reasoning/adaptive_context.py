"""Model-facing context for the adaptive controller. The full execution ledger stays in the trace."""
import hashlib
import json
import re

from jsonschema import Draft202012Validator

from . import adaptive_contract as c
from .agent_concise import VisualPrompt
from .agent_grammar import _object
from .agent_tools import bounded_text
from .agent_worker import strict_json

CONTRACT = 'question-evidence-brief'
TOOLS = ('uniform spreads views across an interval; aks finds appearances using a visual query; '
         'point shows a named instant; native reads adjacent frames from an edge or shown frame, '
         'forward or backward.')
# Hints and finding types only for obligations in this question. Tool selection is always Qwen's.
GUIDES = {
    'coverage': ('Sample across the requested interval.', ('coverage',)),
    'identity': ('Compare distinguishing features in both views.', ('comparison',)),
    'first': ('Find a sighting and check the earlier side of its boundary.', ('present','before')),
    'last': ('Find a sighting and check the later side of its boundary.', ('present','after')),
    'departure': ('Look for visible-before, consecutive absent frames and return.', ('before','absent','returned')),
    'duration': ('Pair each onset with its end.', ('onset','end')),
    'before': ('Locate the reference event and compare the earlier view.', ('anchor','before')),
    'after': ('Locate the reference event and compare the later view.', ('anchor','after')),
    'count': ('Distinguish separate instances or episodes when counting.', ('instance','absent','coverage')),
    'retrieval': ('Identify the object and look for its later removal.', ('present','returned','coverage')),
    'absence': ('Distinguish a clear absence from an obscured view.', ('absent',)),
    'cooccurrence': ('Look for distinct objects in the same view.', ('feature',)),
    'order': ('Establish the sequence using dated sightings.', ('before','anchor','after')),
    'quadrant': ('Locate the object center relative to the image center in each sampled view.', ('position','absent')),
}


def tests(q):
    result = c.explicit_tests(q.question)
    if re.search(r'quadrant|relative to the image cent(?:er|re)', q.question, re.I):
        result.append('quadrant')
    if 'chronological order' in q.question.lower():
        result.append('order')
    if 'departure' not in result and re.search(r'leave.+re-enter', q.question, re.I):
        result.append('departure')
    # In this phrasing the first/last words specify the ordering of onsets.
    if 'order' in result and 'from first to last' in q.question.lower():
        result.remove('last')
    return result


def finding_types(q):
    return list(dict.fromkeys(['feature', 'unclear', 'disputed', *(role for t in tests(q) for role in GUIDES[t][1])]))


def header(q):
    # Preserve negation, examples, answer options and the original clock/format wording.
    clocks = ', '.join(f"{t['literal']} = {t['seconds']:g}s" for t in c.bindings(q).values())
    return q.question + f'\nVideo interval {q.start:g}–{q.end:g}s.' + (' Named times: ' + clocks + '.' if clocks else '')


def hints(q):
    return ' '.join(GUIDES[t][0] for t in tests(q))


def tool_menu(q, quota):
    names = ', '.join(c.regions(q))
    return (f'{TOOLS} Choose a region ({names} or [start,end] seconds) and how many views '
            f'you need, up to {quota} new frames in total.')


def plan_prompt(q, budget):
    return '\n'.join(filter(None, (
        header(q), 'What would you need to see to answer this question? Identify the evidence and any prerequisite in one sentence.',
        hints(q), tool_menu(q, budget['packet_quota']), 'Request the first useful images.',
    )))


def schema(stage, q, ids=(), *, can_search=True, must_search=False, quota=32):
    text = {'type':'string'}
    actions = c.action_choices(stage, ids, q, minimum=1, quota=64 if stage=='plan' else max(1,quota))
    if stage == 'plan':
        return _object(dict(evidence_needed=text, actions=actions))
    finding = _object(dict(kind=c.enum(finding_types(q)), frames=c.array(c.enum(ids), min(16,len(ids)), 1), seen=text))
    decisions = []
    if not must_search or not can_search:
        decisions.append(_object(dict(enough=text)))
    if can_search:
        decisions.append(_object(dict(missing=text, actions=actions)))
    else:
        decisions.append(_object(dict(unresolved=text)))
    return _object(dict(findings=c.array(finding, 10), next={'anyOf':decisions} if len(decisions)>1 else decisions[0]))


def grammar(stage, q, ids, **options):
    body = c.compact(schema(stage,q,ids,**options))
    compile_options = dict(any_whitespace=False, separators=[',',':'])
    return dict(stage=stage, schema=body, compile_options=compile_options,
                sha256=hashlib.sha256(c.compact([body,compile_options]).encode()).hexdigest())


def validate(value, contract):
    error = next(Draft202012Validator(contract).iter_errors(value), None)
    if error:
        raise ValueError(f'Invalid response at {list(error.absolute_path)}: {error.message[:180]}')


def actions(items, q, objective, maximum, shown=(), item_schema=None):
    normalized, rejected = [], []
    for item in items:
        try:
            if item_schema is not None:
                validate(item, item_schema)
            a = c.normalize_action(item,q,'R1',objective,maximum,shown)
            if len(normalized) >= 4 or a['quota'] + sum(x['quota'] for x in normalized) > maximum:
                raise ValueError('Packet allowance exceeded')
            normalized.append(a)
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append(dict(proposed=item, reason=str(exc)))
    return normalized, rejected


def parse_plan(raw, q):
    p = strict_json(raw)
    validate(p, schema('plan', q))
    aim = bounded_text(p['evidence_needed'], 2048).strip()
    selected, rejected = actions(p['actions'],q,aim,64)
    return make_plan(q, aim, selected, rejected)


def make_plan(q, aim, selected, rejected, *, valid=True):
    # R1 owns acquisition. Clause checks are internal and do not become new model tasks.
    requirements = []
    for i, role in enumerate(['visual', *tests(q)],1):
        requirements.append(dict(id=f'R{i}', role=role, source=q.question, operands=c.literal_operands(q),
                                 evidence=aim, follow_up=GUIDES[role][0] if role in GUIDES else aim,
                                 origin='model' if i==1 and valid else 'question safeguard',
                                 excluded_classes=re.findall(r'\bdo not count\s+(\w+)',q.question,re.I)))
    return dict(task=q.question, evidence_needed=aim, search_if=[], requirements=requirements,
                initial_actions=selected, planner_contract=CONTRACT,
                diagnostics=dict(schema_valid=valid, executable_actions=len(selected), rejected_actions=rejected))


def shortened(text, limit):
    text = ' '.join(text.split())
    return text if len(text)<=limit else text[:limit-1]+'…'


def remembered(history, shown, frames):
    # Keep a recent citation for each distinct kind first, preferring the views available again.
    unique = {}
    for o in reversed(history):
        key = (o['role'], o['visible_feature'].casefold(), tuple(o['cited_frame_ids']))
        unique.setdefault(key, o)
    ordered = sorted(unique.values(), key=lambda o: not bool(set(shown).intersection(o['cited_frame_ids'])))
    first = {}
    for o in ordered:
        first.setdefault(o['role'], o)
    chosen = list(first.values())
    chosen.extend(o for o in ordered if o not in chosen)
    lines = []
    for o in chosen[:6]:
        ids = sorted(set(o['cited_frame_ids']))
        cite = ','.join(map(str,ids[:3]))
        if len(ids) > 3:
            cite += f'…{ids[-1]} ({len(ids)} cited)'
        first, last = (frames[i]['seconds'] for i in (ids[0],ids[-1]))
        when = f'{first:g}s' if first == last else f'{first:g}–{last:g}s'
        lines.append(f"{o['role']} at {when} [IDs {cite}]: {shortened(o['visible_feature'],160)}")
    return lines


def acquisition_summary(records):
    lines = []
    for a in records:
        tool = a['proposed']['tool']
        span = a.get('sampled_span')
        where = f' at {span[0]:g}–{span[1]:g}s' if span else ''
        reason = a.get('error') or a.get('short_reason')
        note = f' ({shortened(reason,80)})' if reason else ''
        lines.append(f"{tool} returned {a['returned']}/{a['requested']}{where}{note}")
    return '; '.join(lines)


def structural_gap(q, frames, representative):
    """Identify an impossible finish before generation using only actual frame locations."""
    for op in c.literal_operands(q):
        if op['use'] in ('start','end','length'):
            continue
        try:
            v = c.resolve_operand(op, c.bindings(q), q)
        except ValueError:
            return 'A named time is outside the available video.'
        if v and not any(f['seconds'] <= v.seconds < f['end_seconds'] for f in frames.values()):
            return f'The displayed view at {v.seconds:g}s is missing.'
    roles = tests(q)
    needs_sample = 'coverage' in roles or ('count' in roles and not any(
        op['use']=='point' for op in c.literal_operands(q)))
    if needs_sample and len(set(frames).intersection(representative)) < 2:
        return 'A uniform sample across the requested interval is missing.'
    return ''


def inspect_prompt(q, aim, history, missing, packet, shown, frames, remaining, gap, *, can_search, must_search):
    lines = [header(q), 'Evidence sought: '+shortened(aim,320)]
    prior = remembered(history,shown,frames)
    if prior:
        lines.append('Earlier findings:\n'+'\n'.join(prior))
    if missing and missing != aim:
        lines.append('Still needed: '+shortened(missing,240))
    if gap and gap != missing:
        lines.append(gap)
    lines.append('This lookup: '+acquisition_summary(packet))
    instructions = ['Cite the frame IDs for each visible finding. Use the most specific kind: ' +
                    ', '.join(finding_types(q)) + '. Mark obscured views unclear and conflicting evidence disputed.', hints(q)]
    if can_search:
        instructions.append(tool_menu(q,remaining))
        instructions.append('Choose images that could resolve the missing evidence.' if must_search else
                            'If the evidence answers the question, finish. Otherwise name what is missing and request the next useful images.')
    else:
        instructions.append('No further images are available. Say whether the evidence is sufficient or what remains unresolved.')
    return VisualPrompt('\n'.join(lines), ' '.join(filter(None,instructions)))


def parse_inspection(raw, q, ids, options):
    p = strict_json(raw)
    spec = schema('inspect', q, ids, **options)
    # Validate findings and choice atomically. Check each proposed action separately so a
    # bad region/anchor cannot erase a genuine observation or a sibling executable action.
    branch = spec['properties']['next']
    item_schema = None
    for choice in branch.get('anyOf',[branch]):
        if 'actions' in choice['properties']:
            item_schema = choice['properties']['actions']['items']
            choice['properties']['actions']['items'] = {'type':'object'}
    validate(p, spec)
    obs = []
    for finding in p['findings']:
        role = finding['kind']
        # Multiple mentions of the same displayed frame are a single citation, not independent evidence.
        cited = list(dict.fromkeys(finding['frames']))
        obs.append(dict(rid='R1', role=role, cited_frame_ids=cited, visible_feature=bounded_text(finding['seen'],1024),
                        visibility='unclear' if role=='unclear' else 'clear',
                        assessment={'unclear':'unclear','disputed':'contradicts'}.get(role,'supports')))
    nxt = p['next']
    reason = bounded_text(next(iter(nxt.values())) if 'actions' not in nxt else nxt['missing'],1024)
    model_decision = 'FINISH' if 'enough' in nxt else ('SEARCH' if 'actions' in nxt else 'LIMITED')
    selected, rejected = actions(nxt.get('actions',[]),q,reason,options.get('quota',32),ids,item_schema)
    return dict(observations=obs, reason=reason, decision=model_decision, actions=selected, rejected_actions=rejected)


def verify(q, req, evidence, frames, representative, finish):
    # Findings are written once. Project only pertinent ones onto each clause.
    role = req['role']
    applicable = set(GUIDES[role][1]) if role in GUIDES else set(finding_types(q))
    relevant = [o for o in evidence if o['role'] in applicable and o['visibility'] == 'clear' and o['assessment'] == 'supports']
    # A scoped frame can establish a named point while a different finding witnesses the relation.
    # Verify point containment at the question level, and explicitly within identity/retrieval tests.
    scoped = dict(req, operands=[op for op in req['operands']
                  if op['use'] in ('start','end') or role in ('identity','retrieval','count')
                  or (role == 'visual' and op['use'] != 'length')
                  or (role in ('before','after') and op['use'] == 'length')])
    converted = [dict(o,role='feature' if o['role']=='position' else o['role']) for o in relevant]
    if role in ('coverage','count'):
        # Actual uniformly sampled frames establish sampling provenance. A clear cited
        # visual finding can witness that sample without a duplicate "coverage" record.
        for o in evidence:
            ids = [i for i in o['cited_frame_ids'] if i in representative]
            if ids and o['visibility'] == 'clear' and o['assessment'] == 'supports':
                converted.append(dict(o,role='coverage',cited_frame_ids=ids))
    if role == 'quadrant':
        converted = [o for o in converted if o['role']=='absent' or re.search(r'\b(?:top|bottom)[\s/-]+(?:left|right)\b',
                                                        o['visible_feature'],re.I)]
    return c.verify_requirement(q, scoped, converted, frames, representative,
                                dict(status='supported' if finish else 'open', need=''))
