"""Question-local adaptive acquisition followed by one clean baseline answer."""

import copy
import time
from dataclasses import asdict, dataclass

from . import adaptive_interface as brief, adaptive_contract as contract
from . import m5_prompts as m5, provisional_qa as qa
from .adaptive_tools import result_check
from .agent_tools import Request
from .heico import prediction_seed, split_output
from .agent_time import benchmark_answer, seconds_question, temporal_seconds_grammar


VERSION = 'adaptive-v1'


@dataclass(frozen=True)
class Budget:
    packets: int = 3
    attempts_per_packet: int = 4
    calls: int = 5
    unique: int = 96
    presentations: int = 208
    initial: int = 64
    follow_up: int = 32
    comparisons: int = 8
    input_tokens: int = 55296
    output_tokens: int = 3328
    seconds: int = 720
    control_seconds: int = 120
    final_seconds: int = 180


STAGE_CAPS = {'plan': (2048, 512), 'inspect': (12288, 768), 'final': (16384, 512)}


def signature(a):
    return (
        a['tool'],
        tuple(a['region']),
        ' '.join(a.get('query', '').casefold().split()),
        a.get('anchor'),
        a.get('direction'),
    )


class BudgetLimit(ValueError):
    """An admitted packet cannot fund its next model call."""


class Trajectory:
    stage_caps = STAGE_CAPS
    version = VERSION
    prompt_profile = None
    def __init__(self, request, run_id, backend, model, sink, budget=Budget(), clock=time.monotonic):
        if not isinstance(request, Request):
            raise TypeError('Expected sanitized request')
        self.q, self.run_id, self.backend, self.model, self.sink = request, run_id, backend, model, sink
        self.b, self.clock, self.started = budget, clock, clock()
        self.frames, self.inspected, self.cited, self.final_ids = {}, set(), set(), []
        self.history, self.actions, self.calls = [], [], []
        self.checks, self.needs = {}, {}
        self.correction_used = False
        self.latest_need = ''
        self.tried = set()
        self.packet = self.seq = self.attempts = self.presentations = 0
        self.retrieval_seconds = self.preparation_seconds = self.decode_seconds = 0.0
        self.decoded = 0
        self.stop, self.final_error, self.final_prepared = None, None, None

    def remaining(self):
        b = self.b
        return dict(
            seconds=max(0, round(b.seconds - (self.clock() - self.started), 3)),
            final_reserve_seconds=b.final_seconds,
            calls=b.calls - len(self.calls),
            packets=b.packets - self.packet,
            new_frames=b.unique - len(self.frames),
            packet_quota=b.initial if self.packet <= 1 else b.follow_up,
            attempts_per_packet=b.attempts_per_packet,
            comparison_views=b.comparisons,
            presentations=b.presentations - self.presentations,
            final_union=len(self.frames),
            input_tokens=b.input_tokens - sum(c['metrics'].get('input_tokens', 0) for c in self.calls),
            output_tokens=b.output_tokens - sum(c['metrics'].get('output_tokens', 0) for c in self.calls),
        )

    def snapshot(self):
        costs = {
            k: (
                sum(c['metrics'][k] for c in self.calls)
                if all(k in c['metrics'] for c in self.calls)
                else None
            )
            for k in ('input_tokens', 'visual_tokens', 'output_tokens', 'elapsed_seconds')
        }
        return dict(
            controller=self.version,
            planner_contract=brief.CONTRACT,
            request=asdict(self.q),
            frames=[self.frames[i] for i in sorted(self.frames)],
            inspected_ids=sorted(self.inspected),
            cited_ids=sorted(self.cited),
            final_ids=self.final_ids,
            unique_frames=len(self.frames),
            presentations=self.presentations,
            model_calls=len(self.calls),
            retrieval_calls=self.attempts,
            retrieval_seconds=self.retrieval_seconds,
            costs=costs,
            preparation_seconds=self.preparation_seconds,
            decode_seconds=self.decode_seconds,
            decoded_frames=self.decoded,
            stop_reason=self.stop,
            observations=self.history,
            correction_used=self.correction_used,
            structural_checks=self.checks,
            open_needs=self.needs,
        )

    def emit(self, tool, args=None, result=None, error=None, call_id=None, model=None):
        self.sink(
            copy.deepcopy(
                dict(
                    schema=2,
                    run_id=self.run_id,
                    question_id=self.q.question_id,
                    event_id=self.seq,
                    step_id=self.packet,
                    call_id=call_id,
                    tool=tool,
                    arguments=args or {},
                    result=result,
                    error=error,
                    model=model,
                    state=self.snapshot(),
                )
            )
        )
        self.seq += 1

    def prepare(self, kind, frames, prompt):
        if kind == 'final' and self.prompt_profile == brief.ALL_SECONDS:
            prompt = qa.ProvisionalPrompt(seconds_question(self.q.question) +
                                          '\nReply with only the answer in the requested format.', seconds_labels=True)
        start = self.clock()
        try:
            prepared = self.model.prepare(self.q, frames, prompt)
        finally:
            self.preparation_seconds += self.clock() - start
        self.decode_seconds += prepared.inputs.get('decode_seconds', 0)
        self.decoded += prepared.inputs.get('decoded_frames', 0)
        return prepared

    def call(self, kind, ids, prepared, *, deadline=None, grammar=None, context=None):
        input_cap, output_cap = self.stage_caps[kind]
        remaining = self.remaining()
        final = kind == 'final'
        seconds = min(
            self.b.final_seconds if final else self.b.control_seconds,
            remaining['seconds'] - (0 if final else self.b.final_seconds),
        )
        if deadline is not None:
            seconds = min(seconds, deadline - self.clock())
        if (
            seconds <= 0
            or remaining['calls'] < (1 if final else 2)
            or remaining['presentations'] < len(ids) + (0 if final else len(self.frames))
            or prepared.metrics['input_tokens']
            > min(input_cap, remaining['input_tokens'] - (0 if final else 16384))
            or output_cap > remaining['output_tokens'] - (0 if final else 512)
        ):
            if self.version != VERSION:
                raise BudgetLimit(f'{kind}: input={prepared.metrics["input_tokens"]}/{input_cap}, output allowance={output_cap}, '
                                  f'images={len(ids)}, timeout={seconds:g}, remaining={remaining}')
            raise ValueError(f'{kind} would exceed reserved budget')
        cid = len(self.calls)
        seed = prediction_seed(
            2026, self.q.question_id if final else f'{self.q.question_id}:{kind}:{self.packet}'
        )
        if grammar is not None:
            prepared.inputs['output_grammar'] = grammar
        elif kind in ('plan', 'inspect'):
            options = self.inspection_options if kind == 'inspect' else {}
            prepared.inputs['output_grammar'] = brief.grammar(kind, self.q, ids, prompt_profile=self.prompt_profile, **options)
        args = dict(frame_ids=ids, seed=seed, max_tokens=output_cap, timeout=seconds)
        if context is not None:
            args.update(context)
        if kind == 'inspect':
            args['decision_options'] = self.inspection_options
            args['feedback'] = self.feedback
        if kind == 'select_correction':
            self.correction_used = True
            self.emit('corrective_decision', result=dict(feedback=self.feedback))
        self.calls.append(dict(kind=kind, metrics={}))
        self.presentations += len(ids)
        self.emit(kind + '_start', args, call_id=cid, model=dict(inputs=prepared.inputs, raw_output=None))
        start = self.clock()
        raw, error, details = None, None, {}
        metrics = {k: prepared.metrics[k] for k in ('input_tokens', 'visual_tokens')}
        try:
            raw, measured, details = self.model.generate(prepared, output_cap, seconds, seed)
            metrics.update(measured)
            if kind in ('inspect', 'provisional'):
                self.inspected.update(ids)
            if final:
                self.final_ids = list(ids)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            metrics['elapsed_seconds'] = self.clock() - start
        self.calls[cid].update(metrics=metrics, details=details)
        self.emit(kind + '_end', args, dict(metrics=metrics, **details), error, cid, dict(raw_output=raw))
        if error:
            raise ValueError(error)
        return raw, details

    def gaps(self, region=None, frames=None):
        lo, hi = region or (self.q.start, self.q.end)
        pool = self.frames if frames is None else frames
        times = sorted({lo, hi, *(f['seconds'] for f in pool.values() if lo < f['seconds'] < hi)})
        return sorted(zip(times, times[1:]), key=lambda pair: pair[0] - pair[1])

    def planner_prompt(self):
        return brief.plan_prompt(self.q, self.remaining(), prompt_profile=self.prompt_profile)

    def initialize(self):
        raw = None
        try:
            p = self.prepare('plan', [], self.planner_prompt())
            raw, _ = self.call('plan', [], p)
            plan = brief.parse_plan(raw, self.q, prompt_profile=self.prompt_profile)
            error = None
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            error = str(exc)
            plan = dict(evidence_needed='', initial_actions=[], planner_contract=brief.CONTRACT,
                        diagnostics=dict(schema_valid=False, rejected_actions=[], executable_actions=0))
        self.needs = {'question': self.q.question}
        self.feedback = ''
        self.plan = plan
        self.requested_regions = plan.get('requested_regions', [])
        self.emit('validated_plan', result=plan, error=error)
        if plan['initial_actions']:
            return plan['initial_actions'], 'model'
        return self.initial_fallback(), 'recovery'

    def initial_fallback(self):
        points = {}
        for op in contract.literal_operands(self.q):
            if op['use'] in ('start', 'end', 'length'):
                continue
            try:
                value = contract.resolve_operand(op, contract.bindings(self.q), self.q)
            except ValueError:
                continue
            if value and value.kind == 'timestamp':
                t = value.seconds
                points[t] = dict(tool='point', rid='question', objective=f'Inspect the view at {t:g}s',
                                 region=[t,t], quota=1)
        if points:
            return list(points.values())[:self.b.attempts_per_packet]
        action = dict(tool='aks', rid='question', region=[self.q.start, self.q.end], quota=self.b.initial,
                      query=self.q.question, objective='Recover evidence for the original question')
        if self.q.start == self.q.end:
            action.update(tool='point', quota=1)
            del action['query']
        return [action]

    def productive(self, action):
        if action['tool'] in ('uniform', 'aks') or signature(action) not in self.tried:
            return True
        matches = [r for r in self.actions if signature(r['proposed']) == signature(action)]
        if not matches:
            return False
        # Enlarging a previously full native bracket can reach a different transition.
        if action['tool'] == 'native':
            return all(r['requested'] < action['quota'] for r in matches) and any(
                r['returned'] == r['requested'] for r in matches
            )
        # A cached point can participate in a new comparison objective within a packet.
        return (
            action['tool'] == 'point'
            and all(r['proposed']['objective'].casefold() != action['objective'].casefold() for r in matches)
            and any(r['returned'] for r in matches)
        )

    def acquire(self, actions, origin):
        """Collect a chronological packet. Exclusions apply only where nonconsecutive sampling is defined."""
        candidates, previous = {}, set(self.frames)
        self.packet_records = []
        queue = [(a, origin) for a in actions]
        requested_regions = iter(self.requested_regions) if self.prompt_profile == brief.ORIGINAL_TIME else None
        limit = self.b.initial if self.packet == 1 else self.b.follow_up
        initial_fallback_available = self.packet == 1 and origin == 'model'
        for _ in range(self.b.attempts_per_packet):
            remaining = self.remaining()
            time_left = remaining['seconds'] - self.b.final_seconds
            if time_left <= 0:
                if self.version == qa.POLICY:
                    raise BudgetLimit(f'retrieval time remaining={remaining["seconds"]}s, final reserve={self.b.final_seconds}s')
                break
            if not queue:
                if candidates or not initial_fallback_available:
                    break
                initial_fallback_available = False
                queue.extend((a, 'recovery') for a in self.initial_fallback())
            proposed, source = queue.pop(0)
            a = dict(proposed)
            sig = signature(a)
            seen = set(candidates) | previous
            quota = min(a['quota'], limit - len(set(candidates) - previous), self.b.unique - len(seen))
            if a['tool'] in ('point', 'native'):
                quota = min(a['quota'], quota + min(self.b.comparisons, len(previous)))
            record = dict(
                proposed=proposed,
                requested=proposed['quota'],
                admitted=max(0, quota),
                returned=0,
                frame_ids=[],
                origin=source,
            )
            result, error = None, None
            if requested_regions is not None and source == 'model':
                record['requested_region'] = next(requested_regions)
            start = self.clock()
            self.attempts += 1
            try:
                if not self.productive(a):
                    raise ValueError('Previously attempted objective/region/tool with no new discriminator')
                self.tried.add(sig)
                if quota <= 0:
                    raise ValueError('No frame capacity')
                if (
                    a['tool'] == 'native'
                    and isinstance(a['anchor'], int)
                    and a['anchor'] not in self.inspected
                ):
                    raise ValueError('Unknown visual anchor')
                a['quota'] = quota
                args = dict(action=a, exclude_ids=[] if a['tool'] in ('native', 'point') else sorted(seen))
                if hasattr(self.backend, 'timeout'):
                    self.backend.timeout = min(60, time_left)
                result = result_check(self.backend.retrieve(self.q, args), self.q, args)
                frames = result['frames']
                record.update(
                    executed=a,
                    returned=len(frames),
                    frame_ids=[f['id'] for f in frames],
                    sampled_span=[frames[0]['seconds'], frames[-1]['seconds']] if frames else None,
                    largest_unsampled=self.gaps(a['region'], {f['id']: f for f in frames})[:3],
                    short_reason=result['fallback'] or ('available region' if len(frames) < quota else None),
                )
                for f in frames:
                    if f['id'] in self.frames and (
                        self.frames[f['id']]['seconds'],
                        self.frames[f['id']]['end_seconds'],
                    ) != (f['seconds'], f['end_seconds']):
                        raise ValueError('Cached native PTS changed')
                    candidates[f['id']] = dict(f, video=self.q.video, source_step=self.packet)
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
                record['error'] = error
            self.retrieval_seconds += self.clock() - start
            self.packet_records.append(record)
            self.actions.append(record)
            self.emit('retrieve', record, result, error)
        for omitted, source in queue:
            self.emit('action_omitted', dict(proposed=omitted, origin=source), error='packet attempt/time limit')
        new = sorted(set(candidates) - previous)
        points = {i for a in self.packet_records if a['proposed']['tool'] == 'point' for i in a['frame_ids']}
        new = sorted(new, key=lambda i: (i not in points, i))
        capacity = min(limit, self.b.unique - len(previous))
        old = sorted(
            set(candidates) & previous
            | {
                i
                for i, f in self.frames.items()
                if any(
                    f['seconds'] <= v['seconds'] < f['end_seconds']
                    for v in contract.bindings(self.q).values()
                )
            }
        )
        cited = [i for o in reversed(self.history) for i in o['frames']]
        old = list(dict.fromkeys(old + cited))[: self.b.comparisons]
        # A repeat supplying only old images cannot improve the same objective.
        if not new and not (set(old) - self.inspected):
            return [], None
        admission_limit = None
        kept = new[:capacity]
        while kept or old:
            union = dict(self.frames)
            union.update({i: candidates[i] for i in kept})
            ids = sorted(set(old + kept))
            if self.remaining()['seconds'] <= self.b.final_seconds:
                admission_limit = f'packet preparation time remaining={self.remaining()["seconds"]}s, final reserve={self.b.final_seconds}s'
                break
            if self.presentations + len(ids) + len(union) > self.b.presentations:
                admission_limit = f'presentations used={self.presentations}, packet={len(ids)}, final={len(union)}, cap={self.b.presentations}'
                if kept:
                    kept.pop()
                else:
                    old.pop()
                continue
            self.inspection_options = self.search_options(ids, union)
            self.feedback = ''
            prompt = self.inspection_prompt(union, ids)
            final = self.prepare('final', [union[i] for i in sorted(union)], None)
            p = self.prepare('inspect', [union[i] for i in ids], prompt)
            if final.metrics['input_tokens'] <= 16384 and p.metrics['input_tokens'] <= 12288:
                self.frames = union
                self.final_prepared = final
                self.emit(
                    'packet_admitted',
                    result=dict(
                        frame_ids=ids,
                        new_ids=sorted(set(ids) - previous),
                        comparison_ids=sorted(set(ids) & previous),
                        omitted_ids=sorted(set(candidates) - set(ids)),
                        final_input_tokens=final.metrics['input_tokens'],
                    ),
                )
                return ids, p
            admission_limit = (f'packet input={p.metrics["input_tokens"]}/12288, '
                               f'final input={final.metrics["input_tokens"]}/16384')
            self.emit(
                'processor_limit',
                result=dict(
                    inspect=p.metrics['input_tokens'], final=final.metrics['input_tokens'], frame_ids=ids
                ),
            )
            # Preserve point comparisons and thin distributed views throughout their sampled span.
            removable = [i for i in kept if i not in points]
            if removable:
                kept.remove(removable[len(removable) // 2])
            elif kept:
                kept.pop()
            else:
                old.pop()
        if self.version == qa.POLICY and admission_limit:
            raise BudgetLimit(admission_limit)
        return [], None

    def search_options(self, ids, union):
        budget = self.remaining()
        quota = min(self.b.follow_up, self.b.unique - len(union),
                    (budget['presentations'] - len(ids) - len(union)) // 2)
        can_search = (quota > 0 and self.packet < self.b.packets and budget['calls'] >= 3
                      and budget['seconds'] > self.b.final_seconds
                      and budget['output_tokens'] >= 2 * STAGE_CAPS['inspect'][1] + STAGE_CAPS['final'][1])
        return dict(can_search=can_search, quota=max(0, quota))

    def inspection_prompt(self, frames, ids):
        return brief.inspect_prompt(self.q, self.plan['evidence_needed'], self.latest_need, self.history,
                                    frames, self.packet_records, shown=ids, feedback=self.feedback, **self.inspection_options)

    def observe(self, ids, prepared):
        while True:
            raw, _ = self.call('inspect', ids, prepared)
            p = brief.parse_inspection(raw, self.q, ids, self.inspection_options)
            for observation in p['observations']:
                brief.add_observation(self.history, observation)
                self.cited.update(observation['frames'])
            gaps = []
            if p['decision'] == 'FINISH' or p['missing_justification']:
                gaps = brief.finish_gaps(self.q, self.history, self.frames, p)
                self.checks = dict(structural='incomplete' if gaps else 'pass', gaps=gaps,
                                   justification=p['justification'], semantic_support='model-reported')
                self.needs = {'question': ' '.join(gaps)} if gaps else {}
            elif p['decision'] == 'SEARCH':
                self.latest_need = p['reason']
                self.needs = {'question': self.latest_need}
                self.checks = {}
            self.emit('verification', result=dict(**p, checks=self.checks, unresolved=self.needs))
            if p['decision'] == 'INVALID' and not p['missing_justification']:
                self.stop = 'limited_invalid_decision'
            elif p['decision'] == 'SEARCH':
                if self.inspection_options['can_search'] and p['actions']:
                    return p['actions']
                self.stop = ('limited_packet_budget' if self.packet >= self.b.packets else
                             'limited_no_feasible_search')
            elif not gaps:
                self.stop = 'voluntary_finish'
            else:
                self.emit('finish_override', result=dict(gaps=gaps))
                options = self.search_options(ids, self.frames)
                if not self.correction_used and options['can_search']:
                    self.inspection_options = options
                    self.feedback = ' '.join(gaps)
                    corrected = self.prepare('inspect', [self.frames[i] for i in ids],
                                             self.inspection_prompt(self.frames, ids))
                    # Charge the repeat as a normal inspection and retain space for the next
                    # requested inspection plus the identical prepared baseline final.
                    remaining = self.remaining()['input_tokens'] - corrected.metrics['input_tokens']
                    if (corrected.metrics['input_tokens'] <= STAGE_CAPS['inspect'][0]
                            and remaining >= STAGE_CAPS['final'][0] + 1):
                        self.correction_used = True
                        self.emit('corrective_decision', result=dict(feedback=self.feedback))
                        prepared = corrected
                        continue
                self.stop = 'limited_unsupported_finish'
            return []

    def run(self):
        actions, origin = self.initialize()
        while self.packet < self.b.packets and not self.stop:
            self.packet += 1
            try:
                ids, prepared = self.acquire(actions, origin)
                if not ids:
                    self.stop = 'limited_no_productive_packet'
                    break
                actions = self.observe(ids, prepared)
                origin = 'model'
            except BudgetLimit as exc:
                self.stop = 'limited_call_budget'
                self.needs = {'budget': str(exc)}
                self.emit('budget_limit', error=str(exc))
            except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
                self.emit('inspection_rejected', error=f'{type(exc).__name__}: {exc}')
                self.stop = 'limited_inspection_error'
        self.stop = self.stop or 'limited_packet_budget'
        self.emit('acquisition_stop', result=dict(reason=self.stop, open_needs=self.needs))
        raw, details = '', {}
        try:
            if not self.frames:
                raise ValueError('No legal image')
            raw, details = self.call('final', sorted(self.frames), self.final_prepared)
        except (ValueError, RuntimeError) as exc:
            self.final_error = str(exc)
        answer = split_output(raw, False)[1]
        prediction = dict(
            id=self.q.question_id,
            question_id=self.q.question_id,
            track=self.q.track,
            video=self.q.video,
            question=self.q.question,
            controller_schema=self.version,
            raw_output=raw,
            prediction=answer,
            hit_token_limit=details.get('hit_token_limit', False),
            timed_out=details.get('timed_out', False),
            frame_indices=self.final_ids,
            frame_timestamps_seconds=[self.frames[i]['seconds'] for i in self.final_ids],
            latency=self.clock() - self.started,
            final_error=self.final_error,
            acquisition_stop_reason=self.stop,
            state=self.snapshot(),
            trace_last_event_id=self.seq,
        )
        if self.prompt_profile == brief.ALL_SECONDS:
            prediction['prediction'], prediction['temporal_conversion'] = benchmark_answer(self.q.question, answer)
        self.emit('prediction', result=prediction)
        return prediction


class ProvisionalTrajectory(Trajectory):
    """Shared acquisition and final handoff, with a visual QA and a text-only selector per packet."""
    version = qa.POLICY
    stage_caps = dict(STAGE_CAPS, provisional=(12288,448), select=(4096,256), select_correction=(4096,192))

    def __init__(self, request, run_id, backend, model, sink, budget=Budget(calls=8), clock=time.monotonic,
                 *, prompt_profile=brief.ORIGINAL_TIME):
        super().__init__(request, run_id, backend, model, sink, budget, clock)
        if prompt_profile is not None and prompt_profile not in (*brief.PROMPT_PROFILES, brief.ALL_SECONDS):
            raise ValueError(f'Unknown provisional prompt profile: {prompt_profile}')
        self.prompt_profile = prompt_profile
        self.provisional_history = []

    def remaining(self):
        budget = super().remaining()
        budget['calls'] += sum(c['kind']=='select_correction' for c in self.calls)
        return budget

    def snapshot(self):
        state = dict(super().snapshot(), provisional_history=self.provisional_history)
        if self.prompt_profile:
            state['prompt_profile'] = self.prompt_profile
        return state

    def inspection_prompt(self, frames, ids):
        # Preserve even the original processor-limit thinning decisions on the first acquisition.
        if self.packet == 1:
            return super().inspection_prompt(frames, ids)
        return self.observer_prompt()

    def observer_prompt(self):
        return qa.qa_prompt(self.q, self.provisional_history, prompt_profile=self.prompt_profile)

    def selector_prompt(self, budget, quota, correction):
        return qa.selector_prompt(self.q, self.frames, self.provisional_history, self.packet_records,
                                  budget, quota, self.feedback, prompt_profile=self.prompt_profile)

    def next_quota(self, budget, correction=False):
        quota = min(self.b.follow_up, budget['new_frames'],
                    (budget['presentations'] - len(self.frames)) // 2)
        needed_calls = 3 if correction else 4
        selector_cap = self.stage_caps['select_correction' if correction else 'select'][1]
        if (budget['packets'] <= 0 or budget['calls'] < needed_calls or
                budget['output_tokens'] < selector_cap + 448 + 256 + 512 or
                budget['seconds'] <= self.b.final_seconds or budget['input_tokens'] <= 16384):
            return 0
        return max(0, quota)

    def select(self, ids, deadline, qa_tokens, correction=False):
        kind = 'select_correction' if correction else 'select'
        budget = self.remaining()
        quota = self.next_quota(budget, correction)
        prompt = self.selector_prompt(budget, quota, correction)
        prepared = self.prepare(kind, [], prompt)
        count = prepared.metrics['input_tokens']
        if not correction and qa_tokens + count > 12288:
            raise BudgetLimit(f'packet {self.packet}: provisional {qa_tokens} + selector {count} exceeds 12288')
        if correction:
            reserve = self.b.final_seconds
            # The correction must leave room for retrieval, one bounded paired round and the final.
            reasons = []
            if not quota:
                reasons.append(f'no further SEARCH capacity with remaining {budget}')
            if count > 4096 or budget['input_tokens'] - count < 12288 + 16384:
                reasons.append(f'correction input={count}/4096, remaining input={budget["input_tokens"]}, next+final reserve=28672')
            seconds = budget['seconds'] - reserve - 60 - self.b.control_seconds
            if seconds <= 0:
                reasons.append(f'remaining seconds={budget["seconds"]}, retrieval/round/final reserve={60+self.b.control_seconds+reserve}')
            if reasons:
                raise BudgetLimit('; '.join(reasons))
            deadline = min(deadline, self.started + self.b.seconds - reserve - 60 - self.b.control_seconds)
        context = dict(selector_budget=budget, quota=quota, feedback=self.feedback, packet_ids=ids)
        grammar = qa.selector_grammar(self.q, ids, quota, prompt_profile=self.prompt_profile)
        raw, _ = self.call(kind, [], prepared, deadline=deadline, grammar=grammar, context=context)
        decision = qa.parse_selector(raw, self.q, ids, quota, prompt_profile=self.prompt_profile)
        self.requested_regions = decision.get('requested_regions', [])
        self.checks = {}
        if decision['decision']=='FINISH':
            frames = {i:self.frames[i] for i in self.inspected}
            gaps = brief.displayed_gaps(self.q, frames, prompt_profile=self.prompt_profile)
            self.checks = dict(structural='incomplete' if gaps else 'pass', gaps=gaps, semantic_support='unverified')
        self.emit('selector_decision', result=dict(**decision, checks=self.checks), call_id=len(self.calls)-1)
        if decision['decision']=='SEARCH' and decision['actions']:
            self.needs = {'question':'SEARCH'}
            return decision['actions']
        if decision['decision']=='FINISH':
            if not self.checks['gaps']:
                self.needs = {}
                self.stop = 'voluntary_finish'
                return []
            self.feedback = ' '.join(self.checks['gaps'])
            self.needs = {'question':self.feedback}
            self.emit('finish_override', result=dict(gaps=self.checks['gaps']))
            if not self.correction_used and self.packet < self.b.packets:
                return self.select(ids, self.clock()+self.b.control_seconds, qa_tokens, correction=True)
            self.stop = 'limited_unsupported_finish'
        elif decision['decision']=='SEARCH':
            self.needs = {'question':'SEARCH', 'remaining':budget, 'quota':quota}
            self.stop = 'limited_packet_budget' if self.packet >= self.b.packets else 'limited_no_feasible_search'
        else:
            self.stop = 'limited_invalid_decision'
        return []

    def observe(self, ids, prepared):
        deadline = self.clock()+self.b.control_seconds
        if self.packet==1:
            prepared = self.prepare('provisional', [self.frames[i] for i in ids],
                                    self.observer_prompt())
        budget = self.remaining()
        if budget['calls'] < 3 or budget['output_tokens'] < 448+256+512:
            raise BudgetLimit(f'provisional/selector/final need 3 regular calls and 1216 output tokens: {budget}')
        cid = len(self.calls)
        raw, details = self.call('provisional', ids, prepared, deadline=deadline)
        self.provisional_history.append(dict(packet=self.packet, call_id=cid, frame_ids=list(ids), raw_text=raw,
                                             timed_out=details.get('timed_out',False),
                                             hit_token_limit=details.get('hit_token_limit',False)))
        return self.select(ids,deadline,prepared.metrics['input_tokens'])


class M5Trajectory(ProvisionalTrajectory):
    """All-seconds acquisition and final QA with role-specific prompt text."""
    def __init__(self, *args, native_fps, prompt_profile=m5.PROFILE, **kwargs):
        if prompt_profile not in (m5.PROFILE, m5.TEMPORAL_GRAMMAR):
            raise ValueError('M5 trajectory requires the M5 profile')
        super().__init__(*args, prompt_profile=brief.ALL_SECONDS, **kwargs)
        self.role_profile = prompt_profile
        self.native_fps = native_fps
        self.lookups = m5.LookupHistory()

    def snapshot(self):
        return dict(super().snapshot(), prompt_profile=self.role_profile, native_fps=self.native_fps)

    def emit(self, tool, args=None, result=None, error=None, call_id=None, model=None):
        self.lookups.record(self.packet, tool, args, result, error, model)
        super().emit(tool, args, result, error, call_id, model)

    def prepare(self, kind, frames, prompt):
        prepared = super().prepare(kind, frames, prompt)
        if kind == 'final' and self.role_profile == m5.TEMPORAL_GRAMMAR:
            grammar = temporal_seconds_grammar(self.q.question)
            if grammar is not None:
                prepared.inputs['output_grammar'] = grammar
        return prepared

    def planner_prompt(self):
        return m5.planner(self.q, self.native_fps, self.remaining()['packet_quota'])

    def observer_prompt(self):
        return m5.observer(self.q, self.provisional_history)

    def selector_prompt(self, budget, quota, correction):
        return m5.selector(self.q, self.native_fps, self.frames, self.provisional_history,
                           self.lookups, budget, quota, self.feedback, self.correction_used or correction)
