"""Independent trace checks, also applied before resuming each completed request."""

import json
from itertools import groupby

from vlm_reasoning import adaptive_context as brief, adaptive_contract as contract, adaptive_interface as interface, heico
from vlm_reasoning import m5_prompts as m5, provisional_qa as qa
from vlm_reasoning.adaptive_controller import STAGE_CAPS, ProvisionalTrajectory
from vlm_reasoning.agent_tools import Request
from vlm_reasoning.dashboard import question_trace, validate_event


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_question(request, events, pred, *, prompt_profile=None):
    from vlm_reasoning.agent_time import benchmark_answer, seconds_question, temporal_seconds_grammar
    q = Request.from_json(request)
    require(
        pred['id'] == q.question_id
        and events[-1]['result'] == pred
        and events[-1]['tool'] == 'prediction'
        and pred['trace_last_event_id'] == len(events) - 1,
        'Prediction linkage',
    )
    split = pred.get('controller_schema') == qa.POLICY
    sealed_profile = prompt_profile
    role_specific = prompt_profile in (m5.PROFILE, m5.TEMPORAL_GRAMMAR)
    if role_specific:
        fps = pred['state']['native_fps']
        lookups = m5.LookupHistory()
        prompt_profile = interface.ALL_SECONDS
    require(prompt_profile is None or (split and prompt_profile in (*interface.PROMPT_PROFILES, interface.ALL_SECONDS)),
            'Unknown prompt profile')
    stage_caps = ProvisionalTrajectory.stage_caps if split else STAGE_CAPS
    raw_history = []
    selector_raw = None
    provisional_input = 0
    histories, shown, frames, executed = [], [], {}, {}
    last_starts, proposals = {}, {}
    requested_regions = []
    semantic = False
    planner_raw = inspect_raw = None
    plan = None
    receipts = {}
    expected_need = ''
    pending_feedback = ''
    corrections = 0
    last_decision = None
    supported_finish = False
    for i, e in enumerate(events):
        validate_event(e, i)
        require(
            e['state']['request'] == request and e['schema'] == 2 and e['run_id'] == events[0]['run_id'],
            'Mixed request or run',
        )
        kind = e['tool']
        require(e['state'].get('prompt_profile') == sealed_profile, 'Trace differs from sealed prompt profile')
        if role_specific:
            require(e['state']['native_fps'] == fps, 'Mixed video FPS')
            lookups.record(e['step_id'], kind, e['arguments'], e['result'], e['error'], e['model'])
        if split:
            require(e['state']['controller']==qa.POLICY, 'Mixed acquisition policy')
            if kind == 'provisional_end' and not e['error']:
                raw_history.append(dict(packet=e['step_id'],call_id=e['call_id'],frame_ids=shown,
                                        raw_text=e['model']['raw_output'],
                                        timed_out=e['result'].get('timed_out',False),
                                        hit_token_limit=e['result'].get('hit_token_limit',False)))
            if kind in ('select_end','select_correction_end'):
                selector_raw = e['model']['raw_output']
            if kind == 'selector_decision':
                require(e['call_id'] in last_starts and last_starts[e['call_id']]['tool'] in
                        ('select_start','select_correction_start'), 'Selector decision call linkage')
                normalized = qa.parse_selector(selector_raw,q,shown,quota,prompt_profile=prompt_profile)
                require(all(e['result'][k]==v for k,v in normalized.items()),'Action selector normalization')
                proposals[e['step_id']+1] = normalized['actions']
                requested_regions = normalized.get('requested_regions', [])
                supported_finish = False
                if normalized['decision']=='FINISH':
                    displayed = {i:frames[i] for h in raw_history for i in h['frame_ids']}
                    gaps = interface.displayed_gaps(q,displayed,prompt_profile=prompt_profile)
                    require(e['result']['checks']==dict(gaps=gaps,structural='incomplete' if gaps else 'pass',
                                                        semantic_support='unverified'),'Displayed-frame FINISH guard')
                    pending_feedback = ' '.join(gaps)
                    supported_finish = not gaps

        if kind == 'plan_end':
            planner_raw = e['model']['raw_output']
        explicit = e['state'].get('planner_contract') == interface.CONTRACT
        compact = e['state'].get('planner_contract') == brief.CONTRACT
        if kind == 'inspect_end':
            inspect_raw = e['model']['raw_output']
        if kind == 'validated_plan' and e['result'].get('planner_contract') in (contract.CONTRACT, brief.CONTRACT, interface.CONTRACT):
            plan = e['result']
            semantic = True
            if not e['error']:
                parsed = (interface.parse_plan(planner_raw,q,prompt_profile=prompt_profile) if explicit
                          else (brief if compact else contract).parse_plan(planner_raw,q))
                require(parsed == e['result'], 'Normalized plan differs from raw output')
            proposals[1] = [] if e['error'] else e['result']['initial_actions']
            requested_regions = plan.get('requested_regions', [])
        if semantic and kind == 'verification':
            proposals[e['step_id'] + 1] = e['result']['actions']
        if explicit and kind == 'corrective_decision':
            corrections += 1
            require(corrections == 1 and pending_feedback and e['result']['feedback']==pending_feedback, 'Unjustified correction')
        if kind == 'retrieve':
            require(1 <= e['step_id'] <= 3, 'Invalid packet')
            executed[e['step_id']] = executed.get(e['step_id'], 0) + 1
            a = e['arguments']
            if explicit and e['step_id'] > 1:
                require(a['origin']=='model', 'Controller-selected follow-up')
            receipts.setdefault(e['step_id'], []).append(a)
            if semantic:
                require(a['origin'] in ('model','recovery'), 'Unknown retrieval origin')
                if a['origin'] == 'model':
                    require(a['proposed'] in proposals.get(e['step_id'], []), 'False model attribution')
                    if prompt_profile == interface.ORIGINAL_TIME:
                        index = executed[e['step_id']] - 1
                        require(a.get('requested_region') == requested_regions[index], 'Changed requested region spelling')
            result = e.get('result')
            if result:
                require(
                    len(result['frames']) == a['returned'] <= a['admitted'] <= a['requested'],
                    'Quota mismatch',
                )
        if kind.endswith('_start'):
            stage = kind[:-6]
            if stage not in stage_caps:
                continue
            args = e['arguments']
            ids = args['frame_ids']
            last_starts[e['call_id']] = e
            inp = e['model']['inputs']
            body = inp['messages'][0]['content']
            images = [x for x in body if x['type'] == 'image']
            require(
                [x['frame_id'] for x in images] == ids == sorted(set(ids))
                and all(x['video'] == q.video for x in images),
                'Prepared image identity/order',
            )
            require(
                len(inp['input_ids'][0]) <= stage_caps[stage][0]
                and args['max_tokens'] == stage_caps[stage][1],
                'Stage token cap',
            )
            if stage == 'plan':
                require(not ids and not executed and not histories, 'Question-first plan')
                if explicit:
                    expected = interface.plan_prompt(q, dict(packet_quota=64), prompt_profile=prompt_profile)
                    if role_specific:
                        expected = m5.planner(q, fps, 64)
                    require(body[0]['text'] == expected, 'Planner question and bindings')
                elif compact:
                    require(body[0]['text'] == brief.plan_prompt(q, dict(packet_quota=64)), 'Planner question and bindings')
                else:
                    context = contract.planner_context(q) if e['state'].get('planner_contract') else contract.question_context(q)
                    require(contract.compact(context) in body[0]['text'], 'Planner question and bindings')
            if explicit and stage=='plan':
                require(inp['output_grammar']==interface.grammar('plan',q,[],prompt_profile=prompt_profile),'Planner grammar')
            if split:
                require(args['seed']==heico.prediction_seed(2026,q.question_id if stage=='final' else
                                    f"{q.question_id}:{stage}:{e['step_id']}"),'Stage seed')
                if stage=='provisional':
                    frames = {f['id']:f for f in e['state']['frames']}
                    shown = ids
                    require(shown and all(x['seconds']==frames[x['frame_id']]['seconds'] for x in images),
                            'Provisional visual PTS')
                    expected = heico.frame_messages(q.question,images,[frames[i]['seconds'] for i in ids])[0]['content']
                    for item in expected:
                        if item['type']=='image':
                            item.update(item.pop('image'))
                    if prompt_profile in (interface.SEMANTIC_SECONDS, interface.ORIGINAL_TIME, interface.ALL_SECONDS):
                        for index, fid in enumerate(ids):
                            stamp = interface.seconds_number(frames[fid]['seconds'])
                            expected[1 + index * 2]['text'] = f'[Frame {stamp} s]\n'
                    expected[-1]['text'] = qa.qa_prompt(q,raw_history,prompt_profile=prompt_profile).last_text
                    if role_specific:
                        expected[-1]['text'] = m5.observer(q,raw_history).last_text
                    require(body==expected and 'output_grammar' not in inp, 'Provisional input or grammar')
                    provisional_input = len(inp['input_ids'][0])
                if stage in ('select','select_correction'):
                    quota = args['quota']
                    feedback = args['feedback']
                    require(raw_history==e['state']['provisional_history'] and raw_history[-1]['packet']==e['step_id']
                            and not ids and args['packet_ids']==shown, 'Selector history or image leakage')
                    expected = qa.selector_prompt(q,frames,raw_history,receipts[e['step_id']],
                                                  args['selector_budget'],quota,feedback,prompt_profile=prompt_profile)
                    if role_specific:
                        expected = m5.selector(q, fps, frames, raw_history, lookups, args['selector_budget'],
                                               quota, feedback, e['state']['correction_used'])
                    require(body==[dict(type='text',text=expected)] and
                            inp['output_grammar']==qa.selector_grammar(q,shown,quota,prompt_profile=prompt_profile),'Selector input or grammar')
                    if stage=='select':
                        require(not feedback and provisional_input+len(inp['input_ids'][0])<=12288,'Round budget')
                    else:
                        require(corrections==1 and feedback==pending_feedback and bool(feedback),'Correction context')
            if stage == 'inspect':
                frames = {f['id']: f for f in e['state']['frames']}
                if explicit:
                    options = args['decision_options']
                    feedback = args['feedback']
                    if feedback:
                        require(corrections==1 and feedback==pending_feedback, 'Correction feedback')
                    expected = interface.inspect_prompt(q, plan['evidence_needed'], expected_need, histories,
                                    frames, receipts[e['step_id']], shown=ids, feedback=feedback, **options)
                    require(body[0]['text'].rstrip('\n')==expected.before_images and
                            body[-1]['text']==expected.after_images and
                            inp['output_grammar']==interface.grammar(stage,q,ids,**options), 'Inspection context or grammar')
                elif compact:
                    pre, post = body[0]['text'].strip(), body[-1]['text']
                    require(pre.startswith(brief.header(q)) and brief.shortened(plan['evidence_needed'],320) in pre
                            and all(line in pre for line in brief.remembered(histories, ids, frames))
                            and brief.acquisition_summary(receipts[e['step_id']]) in pre
                            and (not expected_need or brief.shortened(expected_need,240) in pre
                                 or expected_need == plan['evidence_needed']),
                            'Compact question, outcomes, needs or grounded memory differ')
                    options = args['decision_options']
                    require(inp['output_grammar'] == brief.grammar(stage, q, ids, **options)
                            and (options['can_search'] or 'No further images' in post), 'Inspection choices')
                else:
                    context = json.loads(body[0]['text'])
                    require(context['requirements'] == e['state']['requirements']
                            and context['previous_judgments'] == histories
                            and context['open_needs'] == e['state']['open_needs']
                            and context['bindings'] == contract.bindings(q)
                            and context['question'] == contract.seconds_text(q.question),
                            'Inspection context/history differs')
                require(
                    set(ids) <= frames.keys()
                    and all(x['seconds'] == frames[x['frame_id']]['seconds'] for x in images),
                    'Inspection PTS mismatch',
                )
                shown = ids
            if stage == 'final':
                union = e['state']['frames']
                require(
                    ids == [f['id'] for f in union]
                    and args['seed'] == heico.prediction_seed(2026, q.question_id),
                    'Final union/seed',
                )
                expected = heico.frame_messages(q.question, images, [f['seconds'] for f in union])[0][
                    'content'
                ]
                if prompt_profile == interface.ALL_SECONDS:
                    expected[-1]['text'] = seconds_question(q.question) + '\nReply with only the answer in the requested format.'
                    for index, frame in enumerate(union):
                        expected[1 + index * 2]['text'] = f"[Frame {interface.seconds_number(frame['seconds'])} s]\n"
                for item in expected:
                    if item['type'] == 'image':
                        item.update(item.pop('image'))
                expected_grammar = temporal_seconds_grammar(q.question) if sealed_profile == m5.TEMPORAL_GRAMMAR else None
                require(body == expected and inp.get('output_grammar') == expected_grammar, 'Final handoff or grammar')
        if kind == 'verification':
            require(
                all(set(o['frames'] if explicit else o['cited_frame_ids']) <= set(shown) for o in e['result']['observations']),
                'Wrong citations',
            )
            if explicit:
                normalized = interface.parse_inspection(inspect_raw, q, shown, options)
                last_decision = normalized['decision']
                supported_finish = False
                require(all(e['result'][k]==v for k,v in normalized.items()),'Decision differs from raw output')
                for o in normalized['observations']:
                    interface.add_observation(histories, o)
                if normalized['decision']=='SEARCH':
                    expected_need = normalized['reason']
                if normalized['decision']=='FINISH' or normalized['missing_justification']:
                    gaps = interface.finish_gaps(q,histories,frames,normalized)
                    require(gaps==e['result']['checks']['gaps'],'FINISH prerequisites')
                    supported_finish = last_decision=='FINISH' and not gaps
                    pending_feedback = ' '.join(gaps)
            elif compact:
                normalized = brief.parse_inspection(inspect_raw, q, shown, options)
                require(all(e['result'][key] == value for key,value in normalized.items()), 'Inspection normalization')
                expected_need = e['result']['unresolved'].get('R1','')
            if not explicit:
                histories.extend(e['result']['observations'])
        if kind == 'final_end' and not e['error']:
            raw = e['model']['raw_output']
            answer = heico.split_output(raw, False)[1]
            if prompt_profile == interface.ALL_SECONDS:
                answer, status = benchmark_answer(q.question, answer)
                require(pred['raw_output'] == raw and pred['temporal_conversion'] == status, 'Temporal serialization')
            require(pred['prediction'] == answer, 'Extraction')
    s = pred['state']
    if split:
        require(raw_history==s['provisional_history'] and not s['cited_ids'] and not s['observations'],
                'Invalid raw history or artificial citations')
        kinds = [e['tool'] for e in last_starts.values()]
        require(kinds.count('select_correction_start')==corrections<=1 and len(kinds)-corrections<=8,
                'Regular/corrective call limit')
        for key,limit in [('input_tokens',55296),('output_tokens',3328)]:
            require((s['costs'][key] or 0)<=limit, 'Total '+key)
    if explicit:
        require(s['observations']==histories and s['cited_ids']==sorted({i for o in histories for i in o['frames']}),
                'Final cited observations differ from inspected images')
        require((pred['acquisition_stop_reason']=='voluntary_finish')==supported_finish,
                'Stop differs from verified explicit decision')
        require(s['correction_used']==bool(corrections), 'Corrective call accounting')
    require(
        s['model_calls'] == len(last_starts) <= (9 if split else 5)
        and s['presentations'] <= 208
        and s['unique_frames'] <= 96
        and all(n <= 4 for n in executed.values()),
        'Trajectory budget',
    )
    require(
        pred['acquisition_stop_reason'] != 'voluntary_finish' or not s['open_needs'],
        'Unsupported voluntary stop',
    )
    require(not question_trace(events, pred)['issues'], 'Dashboard cost/link mismatch')
    return dict(
        question_id=q.question_id,
        events=len(events),
        calls=len(last_starts),
        frames=s['unique_frames'],
        stop=pred['acquisition_stop_reason'],
    )


def verify_run(root):
    requests = json.loads((root / 'requests.json').read_text())
    profile = json.loads((root / 'config.json').read_text()).get('prompt_profile')
    results = []
    with (root / 'events.jsonl').open() as seq, (root / 'predictions.jsonl').open() as predictions:
        groups = groupby(map(json.loads, seq), key=lambda e: e['question_id'])
        for request, (qid, events), pred in zip(requests, groups, map(json.loads, predictions), strict=True):
            require(qid == request['question_id'], 'Unexpected trace order')
            results.append(verify_question(request, list(events), pred, prompt_profile=profile))
    return results
