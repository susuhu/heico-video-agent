"""Opt-in provisional visual QA and text-only executable decisions."""
from dataclasses import dataclass
import hashlib

from . import adaptive_contract as c, adaptive_interface as wire
from .agent_grammar import _object
from .agent_time import numeric_question, seconds_number, seconds_question, seconds_text
from .agent_worker import strict_json

POLICY = 'provisional-qa-v1'
FIRST = ('Answer the question based on the currently available visual evidence.\n'
         'Explain any uncertainty in your answer.')
FOLLOW = ('Previous provisional answers may be incomplete or incorrect.\n\n'
          'Revise your answer using the newly displayed visual evidence.\nExplain any remaining uncertainty.')
SELECT = 'Choose the next action based on the available evidence.\n\nThe provisional answer may be incomplete or incorrect.'
POINT = 'For a point action, provide a short objective describing what you want to check at that instant.'
BUDGET_FIELDS = ('seconds','calls','packets','new_frames','presentations','input_tokens','output_tokens')


@dataclass(frozen=True)
class ProvisionalPrompt:
    last_text: str
    seconds_labels: bool = False


def history_text(history, frames=None, *, prompt_profile=None):
    seen = set()
    blocks = []
    for item in history:
        ids, cid = item['frame_ids'], item['call_id']
        label = 'displayed frame IDs ' + c.compact(ids)
        if frames is not None:
            entries = []
            for i in ids:
                value = seconds_number(frames[i]['seconds'])
                entries.append(str(i) if i in seen else f'{i}@{value}')
                seen.add(i)
            label = 'displayed frames (ID@absolute_seconds on first display): ' + ' '.join(entries)
        if prompt_profile in wire.PROMPT_PROFILES:
            when = 'Current' if len(blocks) == len(history) - 1 else 'Earlier'
            blocks.append(f'{when} {label}\nProvisional answer:\n' + item['raw_text'] + '\nEnd provisional answer.\n')
        else:
            raw = item['raw_text']
            if prompt_profile == wire.ALL_SECONDS:
                raw = numeric_question(raw, fractional=True)
            blocks.append(f"Provisional answer from packet {item['packet']}, call {cid}, {label}:\n"
                          + raw + f'\nEnd provisional answer from call {cid}.\n')
    return ''.join(blocks)


def qa_prompt(q, history, *, prompt_profile=None):
    history_profile = wire.ALL_SECONDS if prompt_profile == wire.ALL_SECONDS else None
    prefix = '\n' + history_text(history, prompt_profile=history_profile) if history else ''
    numeric = prompt_profile in (wire.SEMANTIC_SECONDS, wire.ALL_SECONDS)
    question = q.question
    instruction = FOLLOW if history else FIRST
    if numeric:
        question = seconds_question(question) if prompt_profile == wire.ALL_SECONDS else seconds_text(question)
        instruction += '\nIf you give a time, use absolute video seconds for an event and elapsed seconds for a duration.'
    return ProvisionalPrompt(prefix + question + '\n' + instruction,
                             seconds_labels=numeric or prompt_profile == wire.ORIGINAL_TIME)


def selector_prompt(q, frames, history, records, budget, quota, feedback='', *, prompt_profile=None):
    latest = history[-1]
    packet = {i:frames[i] for i in latest['frame_ids']}
    lookup = 'Lookup: ' + wire.receipts(records, packet, prompt_profile=prompt_profile)
    if prompt_profile in wire.PROMPT_PROFILES:
        lines = [wire.header(q, prompt_profile=prompt_profile), lookup]
    else:
        lines = [wire.header(q, prompt_profile=prompt_profile), f"Packet: {latest['packet']}", lookup,
                 'Remaining budget: ' + c.compact({k:budget[k] for k in BUDGET_FIELDS})]
    if feedback:
        if prompt_profile == wire.ALL_SECONDS:
            feedback = numeric_question(feedback, fractional=True)
        lines.append('Finish check: ' + feedback)
    lines.append(history_text(history, frames, prompt_profile=prompt_profile) + SELECT)
    if quota:
        menu = wire.tool_menu(q, quota, True, prompt_profile=prompt_profile)
        if prompt_profile not in wire.SEMANTIC_PROFILES:
            menu = menu.replace('point shows one instant.', 'point shows one instant. ' + POINT, 1)
        lines.append('Return {"decision":"FINISH"} or {"decision":"SEARCH","actions":[...]}.\n' + menu)
    else:
        lines.append('No further retrieval is available. Return {"decision":"FINISH"} or {"decision":"SEARCH"}.')
    return '\n'.join(lines)


def selector_schema(q, ids, quota, *, prompt_profile=None):
    search = dict(decision={'const':'SEARCH'})
    if quota:
        choices = c.action_choices('inspect', ids, q, minimum=1, quota=quota,
                                   original_times=prompt_profile == wire.ORIGINAL_TIME)
        for item in choices['items']['anyOf']:
            if item['properties']['tool']['const'] == 'point':
                item['properties']['objective'] = wire.prose(1024)
                item['required'].append('objective')
        search['actions'] = choices
    return {'anyOf': [_object(dict(decision={'const':'FINISH'})), _object(search)]}


def selector_grammar(q, ids, quota, *, prompt_profile=None):
    schema = c.compact(selector_schema(q, ids, quota, prompt_profile=prompt_profile))
    flags = dict(any_whitespace=False, separators=[',', ':'])
    return dict(schema=schema, compile_options=flags, sha256=hashlib.sha256(c.compact([schema,flags]).encode()).hexdigest())


def parse_selector(raw, q, ids, quota, *, prompt_profile=None):
    actions, rejected = [], []
    source = {'requested_regions': []} if prompt_profile == wire.ORIGINAL_TIME else {}
    try:
        obj = strict_json(raw)
        branches = selector_schema(q, ids, quota, prompt_profile=prompt_profile)['anyOf']
        spec = branches[0] if isinstance(obj,dict) and obj.get('decision')=='FINISH' else branches[1]
        props = dict(spec['properties'])
        if 'actions' in props:
            props['actions'] = dict(props['actions'], items={})
        wire.checked(obj, dict(spec,properties=props))
        for item in obj.get('actions', []):
            try:
                wire.checked(item, spec['properties']['actions']['items'])
                args = dict(item)
                purpose = args.pop('objective', q.question)
                action = c.normalize_action(args, q, 'question', purpose, quota, ids,
                                            original_times=prompt_profile == wire.ORIGINAL_TIME)
                if sum(a['quota'] for a in actions) + action['quota'] > quota:
                    raise ValueError('Combined actions exceed the packet allowance')
                actions.append(action)
                if source:
                    source['requested_regions'].append(item['region'])
            except (ValueError,KeyError,TypeError) as exc:
                rejected.append(dict(proposed=item, reason=str(exc)))
        return dict(**source, decision=obj['decision'],actions=actions,rejected_actions=rejected,error=None)
    except (ValueError,KeyError,TypeError) as exc:
        return dict(decision='INVALID',actions=[],rejected_actions=[],error=str(exc))
