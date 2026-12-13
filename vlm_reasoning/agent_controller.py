"""M3 bounded adaptive controller, independent of Qwen and baseline evaluation.

Observations are unverified model claims. Decisions never execute directly: the
parser, budget checks and M2 tools each validate their own boundary.
"""
import json
import os
import re
import time
from dataclasses import asdict, dataclass

from . import agent_concise, agent_grammar, agent_react
from .agent_answer_contract import final_contract
from .agent_history import InspectionHistory
from .agent_time import TimeValue, format_time, numeric_question, seconds_text, time_math
from .agent_tools import EvidenceState, Limits, bounded_text, frame_ids, integer, interval, keys, number
from .agent_worker import strict_json

CONTROLLER_SCHEMA = 'm3-v1'


@dataclass(frozen=True)
class ControllerLimits:
    """Original M3 budgets, also used by the historical controls."""
    inspection_tokens: int = 768
    final_tokens: int = 256
    input_per_call: int = 12288
    input_total: int = 49152
    output_total: int = 2560
    question_seconds: float = 600
    call_seconds: float = 120
    final_reserve_seconds: float = 120

    def __post_init__(self):
        for key in ('inspection_tokens', 'final_tokens', 'input_per_call', 'input_total', 'output_total'):
            integer(getattr(self, key), 1)
        for key in ('question_seconds', 'call_seconds', 'final_reserve_seconds'):
            if number(getattr(self, key)) == 0:
                raise ValueError('Time limits must be positive')
        if self.input_total < self.input_per_call or self.output_total < self.final_tokens:
            raise ValueError('Token budget cannot reserve final answer')
        if self.question_seconds <= self.final_reserve_seconds:
            raise ValueError('Question deadline must exceed final reserve')


CONCISE_LIMITS = ControllerLimits(final_tokens=512, output_total=2816)


@dataclass(frozen=True)
class PlanningLimits(ControllerLimits):
    """One text-only attempt in addition to C's four visual calls."""
    plan_input: int = 1024
    plan_tokens: int = 192
    plan_seconds: float = 30
    input_total: int = 50176
    output_total: int = 2752
    question_seconds: float = 630

    def __post_init__(self):
        super().__post_init__()
        integer(self.plan_input, 1, self.input_per_call)
        integer(self.plan_tokens, 1)
        if not number(self.plan_seconds):
            raise ValueError('Planner deadline must be positive')


PLAN = '''Choose an initial AKS search for the question. AKS matches a visual phrase to
sparse frame candidates within an absolute time window. It cannot answer questions
or verify events. You have no images. Return exactly one JSON object.
Use {"mode":"default"} to search the original question and full permitted window.
For a specific visual target use {"mode":"targeted","query":"short visual phrase",
"interval_seconds":[start,end],"count":16,"evidence_requirement":"what to look for"}.
Use one search, 1 to 16 frames, a query of at most 256 characters and a requirement
of at most 160 characters. Use numeric absolute seconds within the permitted window.
Only narrow around times supplied by the question. Include all comparison times.
For a whole-window task retain its full scope. Describe needed evidence, never an
answer, visual observation or inferred event time. No markdown or extra fields.
'''


def plan_search(raw, request, default):
    """Turn a completed response into one dispatch. Preserve invalid proposals for review."""
    proposed = None
    try:
        value = strict_json(bounded_text(raw, 16384))
        json.dumps(value, allow_nan=False)  # Overflow literals cannot enter a JSONL trace.
        proposed = value
        if value == {'mode': 'default'}:
            return default, dict(proposed=value, valid=True, reason='explicit_default')
        keys(value, 'mode query interval_seconds count evidence_requirement')
        if value['mode'] != 'targeted':
            raise ValueError('Expected targeted mode')
        bounded_text(value['evidence_requirement'], 160)
        lo, hi = interval(value['interval_seconds'])
        if not request.start <= lo <= hi <= request.end:
            raise ValueError('Plan interval escapes request')
        search = dict(query=bounded_text(value['query'], 256), interval_seconds=[lo, hi],
                      count=integer(value['count'], 1, default['count']), exclude_ids=[])
        return search, dict(proposed=value, valid=True, reason='targeted')
    except (ValueError, OverflowError, RecursionError) as exc:
        return default, dict(proposed=proposed, valid=False, reason='invalid_plan', error=str(exc))


def parse_inspection(raw, request, shown_ids):
    bounded_text(raw, 16384)
    value = strict_json(raw)
    keys(value, 'observations unresolved_needs action')
    observations, needs, action = value['observations'], value['unresolved_needs'], value['action']
    if not isinstance(observations, list) or not 1 <= len(observations) <= 6:
        raise ValueError('Expected 1–6 cited observations')
    for observation in observations:
        keys(observation, 'frame_ids text')
        ids = frame_ids(observation['frame_ids'])
        if not ids or not set(ids) <= set(shown_ids):
            raise ValueError('Observation must cite images in this inspection')
        bounded_text(observation['text'], 240)
    if not isinstance(needs, list) or len(needs) > 4:
        raise ValueError('Expected at most four unresolved needs')
    for need in needs:
        bounded_text(need, 160)
    if not isinstance(action, dict):
        raise ValueError('Expected one action object')
    if action.get('type') == 'finish':
        keys(action, 'type')
    elif action.get('type') == 'retrieve':
        keys(action, 'type query interval_seconds count')
        bounded_text(action['query'], 512)
        lo, hi = interval(action['interval_seconds'])
        if not request.start <= lo <= hi <= request.end:
            raise ValueError('Action interval escapes request')
        integer(action['count'], 1, 24)
        if not needs:
            raise ValueError('Retrieval needs an unresolved evidence need')
    else:
        raise ValueError('Only retrieve or finish is supported')
    return value


def serialize_answer(raw, request):
    """Agent-only typed serialization; never repair or alter baseline answers."""
    value = strict_json(bounded_text(raw, 16384))
    if not isinstance(value, dict):
        raise ValueError('Expected final answer object')
    kind = value.get('kind')
    if kind == 'text':
        keys(value, 'kind text')
        answer = bounded_text(value['text'], 2048).strip()
        if re.search(r'\d+:\d+:\d+', answer):
            raise ValueError('Time answers must use numeric typed serialization')
    elif kind == 'timestamps':
        keys(value, 'kind seconds')
        times = value['seconds']
        if not isinstance(times, list) or not 1 <= len(times) <= 64:
            raise ValueError('Expected 1–64 timestamps')
        for t in times:
            if not request.start <= number(t) <= request.end:
                raise ValueError('Final timestamp escapes request')
        if times != sorted(times):
            raise ValueError('Timestamps must be chronological')
        answer = ', '.join(format_time(TimeValue('timestamp', t)) for t in times)
    elif kind == 'duration':
        keys(value, 'kind intervals_seconds')
        spans = value['intervals_seconds']
        if not isinstance(spans, list) or not 1 <= len(spans) <= 64:
            raise ValueError('Expected duration source intervals')
        total = TimeValue('duration', 0)
        previous = request.start
        for span in spans:
            lo, hi = interval(span)
            if not previous <= lo <= hi <= request.end:
                raise ValueError('Duration intervals must be disjoint and within request')
            total = time_math('add', total, time_math('subtract', TimeValue('timestamp', hi),
                                                    TimeValue('timestamp', lo)))
            previous = hi
        answer = format_time(total)
    else:
        raise ValueError('Unknown final answer kind')
    return answer, value


INSPECTION = '''Inspect only the supplied surgical video images for the question's target time/scope.
Current and previous observations are unverified visual claims. Sparse gaps cannot
establish absence, counts, or duration. Do not answer the question here.
Return exactly one JSON object with only observations, unresolved_needs, and action:
- observations: 1–6 objects with frame_ids and text (nonempty, <=240 chars).
  Aim for 1–3 distinct findings; group matching findings into one observation
  citing multiple frames. frame_ids must be a nonempty list of unique, sorted
  integers from id= on images in THIS call, never absolute_seconds= or earlier images.
- unresolved_needs: 0–4 nonempty strings (each <=160 chars).
- action: {"type":"finish"} if more acquisition is unnecessary or unavailable;
  otherwise an object with type="retrieve", query, interval_seconds, and count.
  query: one short visual search phrase without repeated terms (<=512 chars).
  interval_seconds: two numeric endpoints, start <= end, in absolute video seconds.
  Use absolute_seconds= for image times, never frame IDs or window-relative offsets.
  Stay inside the request window; this permission boundary does not replace the
  question's target time/scope. count: integer 1–24. Retrieval requires an unresolved need.
Leave time conversion and duration arithmetic to Python. No markdown or extra text.
'''

FINAL = '''Answer the question using the supplied chronological union of acquired images.
Sparse frames may leave uncertainty. Return exactly one JSON object with no markdown.
For ordinary answers: {"kind":"text","text":"answer in the requested format"}.
For absolute time answers: {"kind":"timestamps","seconds":[123,456]} in chronological order.
For a time-formatted duration: {"kind":"duration","intervals_seconds":[[123,456]]}.
For total duration use disjoint chronological intervals; Python will subtract and
sum their endpoints. All endpoints/timestamps must stay within the request window.
Use numeric absolute video seconds, never HH:MM:SS strings or window-relative offsets.
Python formats times. Do not add explanations or observations to the answer object.
'''


def prompt(kind, state, history, needs, limits, acquisition_stop=None):
    context = dict(question=numeric_question(state.request.question),
                   interval_seconds=[state.request.start, state.request.end])
    if kind == 'inspect':
        context.update(previous_observations=history[-12:], unresolved_needs=needs,
                       acquired_frames=len(state.frames), remaining_new_frames=min(24, state.capacity()),
                       remaining_retrievals=state.limits.retrieval_calls-state.retrieval_calls,
                       remaining_inspections=state.limits.inspections-
                       sum(c['kind'] == 'inspect' for c in state.calls),
                       note='Acquisition will stop at any enforced budget.')
    else:
        # Summaries guide acquisition only: final reasoning gets the images.
        context['acquisition_stop_reason'] = acquisition_stop
    return (INSPECTION if kind == 'inspect' else FINAL) + '\nREQUEST CONTEXT:\n' + json.dumps(context)


class EventState(EvidenceState):
    def __init__(self, request, run_id, limits, sink):
        super().__init__(request, run_id, limits)
        self.sink = sink

    def event(self, *args, **kwargs):
        event = super().event(*args, **kwargs)
        if self.sink is not None:
            self.sink(event)
        return event


class JsonlSink:
    """Exclusive creation and per-record flush/fsync; no resume or artifact rewrite."""
    def __init__(self, path):
        self.stream = path.open('x', encoding='utf-8')

    def __call__(self, record):
        self.stream.write(json.dumps(record, allow_nan=False) + '\n')
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def close(self):
        self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class BudgetError(RuntimeError):
    pass


class Controller:
    """Model protocol: prepare(request, frames, prompt) -> prepared (inputs, metrics);
    generate(prepared, max_tokens, timeout, seed) -> raw, metrics, details.
    prepare never generates. A generation attempt is charged before dispatch.
    """
    def __init__(self, backend, model, limits=None, evidence_limits=Limits(),
                 clock=time.monotonic, *, inspection_history='default', policy='existing'):
        self.backend, self.model = backend, model
        if inspection_history == 'default':
            inspection_history = getattr(model, 'default_inspection_history', 'concise')
        self.inspection_history = 'repaired' if inspection_history is True else inspection_history
        if self.inspection_history not in (False, None, 'concise', 'repaired', 'frozen'):
            raise ValueError('Unknown inspection history format')
        if policy != 'existing' and (policy not in agent_react.POLICIES or
                self.inspection_history != 'concise' or isinstance(limits, PlanningLimits)):
            raise ValueError('ReAct requires the direct-AKS concise controller')
        self.policy = policy
        if limits is None:
            limits = CONCISE_LIMITS if self.inspection_history == 'concise' else ControllerLimits()
        self.limits, self.evidence_limits, self.clock = limits, evidence_limits, clock

    def run(self, request, run_id, sink=None):
        state = EventState(request, run_id, self.evidence_limits, sink)
        started = self.clock()
        history, needs = [], []
        react = self.policy in agent_react.POLICIES
        previous_search = None
        concise = self.inspection_history == 'concise'
        repaired = self.inspection_history == 'repaired'
        cited = InspectionHistory(repaired=repaired) if self.inspection_history in ('frozen', 'repaired') else None
        raw_final, prediction, serialized = None, '', None
        final_error = None
        acquisition_stop = None
        planning = isinstance(self.limits, PlanningLimits)
        schema = 'm3.3-plan-v1' if planning else CONTROLLER_SCHEMA
        if concise:
            schema += '+concise-v3.1'
        elif cited is not None:
            schema += '+m3.4-history-v2' if repaired else '+m3.4-history'
        settings = dict(controller_schema=schema, limits=asdict(self.limits),
                        evidence_limits=asdict(self.evidence_limits))
        if concise:
            settings['output_constraint'] = 'xgrammar'
            settings['inspection_window_prompt'] = agent_concise.WINDOW_PROMPT
        if react:
            settings['inspection_policy'] = self.policy
        state.event('controller_start', settings)

        def remaining():
            return self.limits.question_seconds - (self.clock() - started)

        def call(kind, ids):
            reserve_time = self.limits.final_reserve_seconds if kind != 'final' else 0
            if remaining() <= reserve_time:
                raise BudgetError('time_budget')
            maximum = self.limits.inspection_tokens if kind == 'inspect' else self.limits.final_tokens
            if kind == 'plan':
                maximum = self.limits.plan_tokens
            reserve_output = self.limits.final_tokens if kind != 'final' else 0
            reserve_input = self.limits.input_per_call if kind != 'final' else 0
            costs = state.snapshot()['costs']
            if costs['input_tokens'] is None or costs['output_tokens'] is None:
                raise BudgetError('unknown_token_cost')
            if costs['output_tokens'] + maximum + reserve_output > self.limits.output_total:
                raise BudgetError('output_token_budget')
            if costs['input_tokens'] + reserve_input >= self.limits.input_total:
                raise BudgetError('input_token_budget')
            windows = {}
            force_search = self.policy == 'react-forced' and not state.calls
            contract = final_contract(request.question) if concise and kind == 'final' else None
            if kind == 'plan':
                question = seconds_text(request.question) if concise else numeric_question(request.question)
                instruction = PLAN + '\n' + json.dumps(dict(question=question,
                                                           interval_seconds=[request.start, request.end]))
            elif concise:
                previous = {i for c in state.calls if c['kind'] == 'inspect' for i in c['frame_ids']}
                context = agent_concise.evidence_text(request, state.frames, previous, ids, history, needs)
                next_count = min(24, state.capacity())
                if (kind == 'inspect' and next_count and state.retrieval_calls < state.limits.retrieval_calls
                        and sum(c['kind'] == 'inspect' for c in state.calls) + 1 < state.limits.inspections):
                    windows = agent_concise.search_windows(request, [f['seconds'] for f in state.frames.values()])
                if react and kind == 'inspect':
                    instruction = agent_react.prompt(context, windows, force_search, previous_search)
                else:
                    instruction = agent_concise.visual_prompt(context, windows, final=kind == 'final', contract=contract)
            else:
                instruction = prompt(kind, state, history, needs, self.limits, acquisition_stop)
            input_limit = self.limits.plan_input if kind == 'plan' else self.limits.input_per_call
            input_limit = min(input_limit, self.limits.input_total - costs['input_tokens'] - reserve_input)
            frames = [state.frames[i] for i in ids]
            if cited is not None and kind != 'plan':
                prepared = cited.prepare(self.model, request, frames, instruction, input_limit, kind=kind)
            else:
                prepared = self.model.prepare(request, frames, instruction)
            if concise and kind != 'plan':
                if contract is not None:
                    prepared.inputs['final_contract'] = asdict(contract)
                prepared.inputs['output_grammar'] = agent_grammar.output_grammar(
                    kind, ids, windows, contract=contract, react=react, force_search=force_search)
            measured_input = integer(prepared.metrics['input_tokens'])
            if kind == 'plan' and prepared.metrics.get('visual_tokens') != 0:
                raise ValueError('Planner input must have zero visual tokens')
            if measured_input > input_limit:
                state.event('model_rejected', {'kind': kind}, result=prepared.inputs, error='input_token_budget')
                raise BudgetError('input_token_budget')
            timeout = min(self.limits.call_seconds, remaining() - reserve_time)
            if kind == 'plan':
                timeout = min(timeout, self.limits.plan_seconds - (self.clock() - started))
            if timeout <= 0:
                raise BudgetError('time_budget')
            # Seed isolation survives a variable number of inspections; final seed
            # is the same question-specific seed policy as the reference baseline.
            from .heico import prediction_seed
            seed_id = request.question_id
            if kind == 'inspect':
                inspections = sum(c['kind'] == 'inspect' for c in state.calls)
                seed_id = f'{request.question_id}:inspect:{inspections}'
            elif kind == 'plan':
                seed_id = f'{request.question_id}:plan'
            seed = prediction_seed(2026, seed_id)
            call_id = state.begin_call(kind, ids, dict(prepared.inputs, max_new_tokens=maximum,
                                                       timeout_seconds=timeout, seed=seed))
            call_start = self.clock()
            try:
                raw, metrics, details = self.model.generate(prepared, maximum, timeout, seed)
                if kind == 'plan':
                    if (metrics.get('input_tokens') != measured_input or metrics.get('visual_tokens') != 0
                            or metrics.get('elapsed_seconds') is None):
                        raise ValueError('Planner cost mismatch')
                    integer(metrics.get('output_tokens'))
            except Exception as exc:
                metrics = dict(input_tokens=measured_input, visual_tokens=prepared.metrics.get('visual_tokens'),
                               output_tokens=None, elapsed_seconds=self.clock()-call_start)
                state.end_call(call_id, None, metrics, error=f'{type(exc).__name__}: {exc}')
                raise
            # Contract checks run after charging the attempted call, including bad model output.
            try:
                if metrics['input_tokens'] != measured_input:
                    raise ValueError('Model input accounting mismatch')
                integer(metrics['output_tokens'], 0, maximum)
                citations = []
                if details.get('hit_token_limit') or metrics['output_tokens'] >= maximum:
                    raise ValueError('output_token_limit')
                if details.get('timed_out') or self.clock()-call_start >= timeout or remaining() <= 0:
                    raise BudgetError('time_budget')
                parsed = None
                if kind == 'inspect':
                    if concise:
                        parsed = (agent_react.parse_decision(raw, ids, windows, force_search) if react
                                  else agent_concise.parse_decision(raw, ids, windows))
                        if parsed['action']['type'] == 'retrieve':
                            parsed['action']['count'] = next_count
                    else:
                        parsed = parse_inspection(raw, request, ids)
                    citations = sorted({i for o in parsed['observations'] for i in o['frame_ids']})
                elif kind == 'final':
                    parsed = serialize_answer(raw, request)
            except (ValueError, BudgetError, RecursionError) as exc:
                state.end_call(call_id, raw, metrics, error=str(exc))
                state.event('model_validation', {'kind': kind}, result=details, error=str(exc), call_id=call_id)
                raise
            state.end_call(call_id, raw, metrics, citations=citations)
            state.event('model_validation', {'kind': kind}, result=details, call_id=call_id)
            return parsed, raw

        args = dict(query=request.question, interval_seconds=[request.start, request.end],
                    count=min(16, state.capacity()), exclude_ids=[])
        if planning:
            try:
                _, raw = call('plan', [])
            except Exception as exc:
                acquisition_stop = str(exc) if isinstance(exc, BudgetError) else 'plan_error'
                state.event('controller_error', {'stage': 'plan'}, error=f'{type(exc).__name__}: {exc}')
            else:
                args, validation = plan_search(raw, request, args)
                state.event('plan_validation', {}, result=dict(validation, selected_search=args),
                            error=validation.get('error'), call_id=0)
        seen = set()
        while acquisition_stop is None:
            if remaining() <= self.limits.final_reserve_seconds:
                acquisition_stop = 'time_budget'
                break
            signature = (args['query'].strip(), tuple(args['interval_seconds']), tuple(sorted(state.frames)))
            if signature in seen:
                acquisition_stop = 'no_progress'
                break
            seen.add(signature)
            if args['count'] < 1 or args['count'] > state.capacity():
                acquisition_stop = 'frame_budget'
                break
            try:
                result = state.retrieve(self.backend, args)
            except Exception:
                acquisition_stop = 'retrieval_error'
                break
            ids = [f['id'] for f in result['frames']]
            if not ids:
                acquisition_stop = 'no_progress'
                break
            try:
                inspection, _ = call('inspect', ids)
            except BudgetError as exc:
                acquisition_stop = str(exc)
                break
            except (ValueError, RecursionError) as exc:
                acquisition_stop = 'invalid_inspection'
                state.event('controller_error', {'stage': 'inspect'}, error=str(exc))
                break
            except Exception as exc:
                acquisition_stop = 'model_error'
                state.event('controller_error', {'stage': 'inspect'}, error=f'{type(exc).__name__}: {exc}')
                break
            if cited is None:
                history.extend(inspection['observations'])
            else:
                cited.accept(inspection, state.frames)
            needs = inspection['unresolved_needs']
            state.event('observations', {}, result=dict(observations=inspection['observations'],
                        unresolved_needs=needs, verified=False))
            action = inspection['action']
            if react:
                previous_search = inspection['react']
                state.event('react_inspection', {'policy': self.policy}, result=previous_search,
                            call_id=len(state.calls)-1)
            state.event('decision', {}, result=action, call_id=len(state.calls)-1)
            if action['type'] == 'finish':
                acquisition_stop = 'finish'
            elif state.retrieval_calls >= state.limits.retrieval_calls or sum(
                    c['kind'] == 'inspect' for c in state.calls) >= state.limits.inspections:
                acquisition_stop = 'acquisition_call_budget'
            else:
                args = dict(query=action['query'], interval_seconds=action['interval_seconds'],
                            count=action['count'], exclude_ids=[])

        state.event('acquisition_stop', {}, result={'reason': acquisition_stop})
        if state.frames and acquisition_stop != 'model_error':
            try:
                (prediction, serialized), raw_final = call('final', sorted(state.frames))
            except Exception as exc:
                final_error = f'{type(exc).__name__}: {exc}'
                state.event('controller_error', {'stage': 'final'}, error=final_error)
                if not state.stop_reason:
                    state.stop('final_not_called')
                finals = [c for c in state.calls if c['kind'] == 'final']
                raw_final = finals[-1]['raw_output'] if finals else None
        else:
            state.stop('no_evidence' if not state.frames else 'model_error')
        result = dict(dataset='heico-focus', question_id=request.question_id, id=request.question_id,
                      video_id=request.video, video=request.video, track=request.track,
                      question=request.question, prediction=prediction, raw_output=raw_final,
                      serialization=serialized, final_error=final_error, controller_schema=schema,
                      acquisition_stop_reason=acquisition_stop, stop_reason=state.stop_reason,
                      latency=self.clock()-started, frame_indices=sorted(state.frames),
                      frame_timestamps_seconds=[state.frames[i]['seconds'] for i in sorted(state.frames)],
                      state=state.snapshot(), trace_last_event_id=len(state.events))
        state.event('prediction', {}, result=result)
        return result
