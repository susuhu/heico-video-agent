"""The two ReAct policies share an inspection contract and the existing retrieval actions."""
from .agent_concise import VisualPrompt
from .agent_time import seconds_text
from .agent_tools import bounded_text, frame_ids, keys
from .agent_worker import strict_json

POLICIES = ('react-forced', 'react-autonomous')


def prompt(context, windows, force_search, previous_search):
    if previous_search:
        context += '\n' + seconds_text(
            f"Previous objective: {previous_search['next_objective']}\n"
            f"Search producing these images: {previous_search['action']['query']}")
    instruction = (
        'Report observations as short findings with native frame_ids from these new images. '
        'Use [] if nothing can be established. State missing_evidence and the next_objective '
        'that would resolve it (use "none" when there is none). '
        'Assess whether these images resolved the previous objective, if any.')
    if windows:
        instruction += ' Use SEARCH to look for the missing visual evidence.'
    if windows and force_search:
        instruction += ' One targeted SEARCH is required on this first inspection.'
    else:
        instruction += (' FINISH with a short justification when further search is unnecessary.' if windows else
                        ' Search budget reached. FINISH with a short justification.')
    return VisualPrompt(context, instruction)


def parse_decision(raw, ids, windows, force_search):
    value = strict_json(bounded_text(raw, 16384))
    keys(value, 'observations missing_evidence next_objective action')
    findings = value['observations']
    if not isinstance(findings, list) or len(findings) > 3:
        raise ValueError('Expected up to three cited observations')
    for finding in findings:
        keys(finding, 'text frame_ids')
        bounded_text(finding['text'], 160)
        refs = finding['frame_ids']
        if not isinstance(refs, list) or not all(type(i) is int for i in refs):
            raise ValueError('Expected native frame IDs')
        if not 1 <= len(refs) <= 4 or not set(frame_ids(sorted(refs))) <= set(ids):
            raise ValueError('Observation must cite current images')
    missing = bounded_text(value['missing_evidence'], 160)
    objective = bounded_text(value['next_objective'], 160)
    proposal = value['action']
    if isinstance(proposal, dict) and proposal.get('type') == 'SEARCH':
        keys(proposal, 'type query window')
        query = bounded_text(proposal['query'], 160)
        window = bounded_text(proposal['window'], 32)
        if window not in windows or query.strip().lower() == 'none':
            raise ValueError('SEARCH requires a visual query and a legal window')
        # A compulsory search can disagree with the model's sufficiency assessment.
        # Preserve that disagreement and dispatch its query without inventing a gap.
        if not force_search and any(s.strip().lower() == 'none' for s in (missing, objective)):
            raise ValueError('SEARCH requires a missing observation, objective, query and legal window')
        action = dict(type='retrieve', query=query, interval_seconds=windows[window])
    else:
        keys(proposal, 'type justification')
        if proposal['type'] != 'FINISH' or (windows and force_search):
            raise ValueError('Illegal inspection action')
        bounded_text(proposal['justification'], 160)
        action = dict(type='finish')
    needs = [] if missing.strip().lower() == 'none' else [missing]
    return dict(observations=findings, unresolved_needs=needs, action=action, react=value)
