"""Output grammars for the concise controller. Semantic checks stay in its parsers."""
import hashlib
import json


def _object(properties, required=None):
    return dict(type='object', properties=properties,
                required=list(properties) if required is None else required,
                additionalProperties=False)


def _list(items, maximum=64):
    return dict(type='array', items=items, minItems=1, maxItems=maximum)


def _final_choices(shape):
    text = {'type': 'string', 'minLength': 1}
    number = {'type': 'number'}
    pair = dict(type='array', items=number, minItems=2, maxItems=2)
    if shape == 'count':
        text = dict(type='string', pattern=r'^[0-9]+$')
    elif shape == 'percentage':
        text = dict(type='string', pattern=r'^[0-9]+(\.[0-9]+)?%$')
    elif shape == 'yes_no':
        text = {'enum': ['yes', 'no']}
    forms = {
        'text': _object(dict(kind={'const': 'text'}, text=text)),
        'timestamps': _object(dict(kind={'const': 'timestamps'},
                                   seconds=_list(number, 1 if shape == 'single_timestamp' else 64))),
        'duration': _object(dict(kind={'const': 'duration'}, intervals_seconds=_list(pair))),
    }
    if shape == 'fallback':
        return list(forms.values())
    if shape in ('single_timestamp', 'timestamp_list'):
        return [forms['timestamps']]
    if shape in ('count', 'percentage', 'classes', 'yes_no'):
        return [forms['text']]
    return [forms[shape]]


def react_choices(ids, windows, force_search):
    text = {'type': 'string', 'minLength': 1, 'maxLength': 160}
    observation = _object(dict(text=text, frame_ids=_list({'enum': list(ids)}, min(4, len(ids)))))
    observations = dict(type='array', items=observation, maxItems=3)
    actions = []
    if windows:
        actions.append(_object(dict(type={'const': 'SEARCH'}, query=text, window={'enum': list(windows)})))
    if not (windows and force_search):
        actions.append(_object(dict(type={'const': 'FINISH'}, justification=text)))
    # Put the evidence fields before the decision in constrained greedy generation.
    return [_object(dict(observations=observations, missing_evidence=text, next_objective=text, action=a))
            for a in actions]


def output_grammar(stage, frame_ids, windows, *, contract=None, compact_lists=True, react=False, force_search=False):
    text = {'type': 'string', 'minLength': 1}
    if stage == 'inspect' and react:
        choices = react_choices(frame_ids, windows, force_search)
    elif stage == 'inspect':
        optional = {}
        if frame_ids:
            cited = _list({'enum': list(frame_ids)}, len(frame_ids))
            optional['finding'] = _object(dict(text=text, frame_ids=cited))
        finish = _object(dict(finish={'const': True}, uncertain=text, **optional), ['finish'])
        choices = [finish]
        if windows:
            search = dict(look_for=text, window={'enum': list(windows)}, **optional)
            choices.append(_object(search, ['look_for', 'window']))
    elif stage == 'final':
        choices = _final_choices(contract.shape if contract else 'fallback')
    else:
        raise ValueError(f'Unknown constrained generation stage: {stage}')

    # Keep the historical schema digest when the compiler uses its defaults.
    schema = json.dumps({'anyOf': choices}, separators=(',', ':'))
    spec = dict(stage=stage, schema=schema)
    identity = schema
    if stage == 'final' and contract and contract.shape == 'timestamp_list' and compact_lists:
        spec['compile_options'] = dict(any_whitespace=False, separators=[',', ':'])
        identity = json.dumps([schema, spec['compile_options']], sort_keys=True, separators=(',', ':'))
    return dict(spec, sha256=hashlib.sha256(identity.encode()).hexdigest())
