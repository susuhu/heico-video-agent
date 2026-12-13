"""Question-local prompt rendering for the M5 evidence observer and selector."""
import json
import math

from . import adaptive_contract as contract, adaptive_interface as wire
from .agent_time import seconds_number
from .provisional_qa import ProvisionalPrompt

PROFILE = 'm5-role-specific-v1'
TEMPORAL_GRAMMAR = 'm5-temporal-grammar-v1'

OBSERVER = """Extract visual evidence that helps answer the original question. Its answer-format restriction applies only to final QA. Write brief prose under these four headings.

Visual observations
Describe question-relevant visible details. Ground each observation in a displayed timestamp or frame ID. Earlier observer notes are fallible. Distinguish them from what is visible in this packet.

Provisional answer
Give your current best answer and identify any inference it requires. If the evidence cannot distinguish the possibilities, say so. Use absolute video seconds for event times and elapsed seconds for durations.

Uncertainty
Identify ambiguous details, visibility limits and gaps. A sighting establishes presence at its displayed instant. Sparse views cannot establish uninterrupted events or video-wide absence.

Missing evidence
Describe the view or comparison that could resolve the uncertainty, or say that the evidence answers the question."""


def question(q):
    header = wire.header(q, prompt_profile=wire.ALL_SECONDS)
    return 'Original question and video interval\n' + q.question + '\n' + header.rsplit('\n', 1)[1]


def inventory(frames):
    return ' '.join(f'{i}@{seconds_number(t)}' for i, t in sorted(frames.items(), key=lambda x: (x[1], x[0]))) or 'None.'


def id_list(ids):
    """Render consecutive IDs as inclusive ranges without losing list order."""
    spans = []
    at = 0
    while at < len(ids):
        end = at + 1
        while end < len(ids) and ids[end] == ids[end - 1] + 1:
            end += 1
        if end - at >= 4:
            spans.append(f'{ids[at]}..{ids[end-1]}')
        else:
            spans.extend(str(i) for i in ids[at:end])
        at = end
    return '[' + ','.join(spans) + ']'


def notes(history):
    blocks = []
    for item in history:
        flags = ', '.join(k for k in ('hit_token_limit', 'timed_out') if item[k])
        blocks.append(f"Packet {item['packet']}, call {item['call_id']}, displayed IDs "
                      + id_list(item['frame_ids']) + (f' ({flags})' if flags else '')
                      + '\n' + item['raw_text'] + f"\nEnd call {item['call_id']}.")
    return '\n'.join(blocks)


def observer(q, history):
    blocks = [notes(history)] if history else []
    return ProvisionalPrompt('\n\n'.join([*blocks, question(q), OBSERVER]), seconds_labels=True)


def menu(q, fps, inspecting):
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('Missing native video FPS')
    catalog = contract.regions(q)
    points = [k for k, (lo, hi) in catalog.items() if lo == hi]
    intervals = [k for k in catalog if k not in points]
    point = ('point(region,objective) verifies one instant. Give a short objective. Use a point name or [t,t].'
             if inspecting else 'point(region) verifies one supplied instant. Use a listed point name.')
    anchors = '"start", "end", or a current packet ID inside the region' if inspecting else '"start" or "end"'
    return '\n'.join((
        f'Point names {contract.compact(points)}. Interval names {contract.compact(intervals)}.',
        point + ' One frame contains that instant; its start may be earlier. No quota field.',
        'uniform(region,quota) samples eligible native indices evenly for broad coverage or coarse interval refinement.',
        'aks(region,quota,query) discovers candidate object or event locations. Give a short visual query and verify the match.',
        f'native(region,quota,anchor,direction) inspects a localized change in consecutive native frames. '
        f'Anchor at {anchors}. Move "forward" or "backward". The anchor counts first. '
        f'At {fps:g} native fps, 10 frames span about {9/fps:.3g} s from first to last start. '
        'Reading outward at an edge gives at most the anchor. Cached frames count toward quota.',
        'For intervals use a listed name or [start,end] in absolute seconds within the window, start < end. '
        'Quota is a positive integer maximum per action. Uniform and AKS skip acquired and pending frames. '
        'Point and native may repeat frames.'))


def planner(q, fps, quota):
    return '\n'.join((wire.header(q, prompt_profile=wire.ALL_SECONDS), wire.PLAN,
                      'Match the temporal scale of the requested views to the evidence you need.',
                      menu(q, fps, False), f'Choose 1–4 actions, at most {quota} requested frames total.'))


class LookupHistory:
    """Project lookup and decision receipts already emitted by the controller."""
    def __init__(self):
        self.attempts = []
        self.returned_times = {}

    def record(self, packet, tool, args, result, error, model):
        if tool in ('plan_end', 'select_end', 'select_correction_end') and model:
            try:
                actions = json.loads(model['raw_output'])['actions']
            except (ValueError, TypeError, KeyError):
                return
            self.attempts.append((packet + 1, 'Requested ' + contract.compact(actions)))
        elif tool in ('validated_plan', 'selector_decision') and result:
            rejected = result.get('diagnostics', result).get('rejected_actions', [])
            if rejected:
                self.attempts.append((packet + 1, 'Rejected ' + contract.compact(rejected)))
        elif tool == 'action_omitted':
            self.attempts.append((packet, 'Undispatched ' + contract.compact(args) + ' ' + str(error)))
        elif tool == 'retrieve':
            for frame in (result or {}).get('frames', []):
                self.returned_times[frame['id']] = frame['seconds']
            self.attempts.append((packet, args))

    def render(self, history):
        packets = {h['packet']: h['frame_ids'] for h in history}
        lines = []
        parameter_sets = {}
        for packet, receipt in self.attempts:
            prefix = f'Packet {packet} '
            if isinstance(receipt, str):
                lines.append(prefix + receipt)
                continue
            action = receipt.get('executed', receipt['proposed'])
            params = {k:v for k,v in action.items() if k not in ('rid', 'objective')}
            key = contract.compact(params)
            if key in parameter_sets:
                description = f"params #{parameter_sets[key]}"
            else:
                parameter_sets[key] = len(parameter_sets) + 1
                description = f"params #{parameter_sets[key]}={key}"
            returned = receipt['frame_ids']
            shown = [i for i in returned if i in packets.get(packet, [])]
            earlier = {i for n, ids in packets.items() if n < packet for i in ids}
            returned_label = ('packet IDs' if returned and returned == packets.get(packet) else id_list(returned))
            outcome = receipt.get('error') or receipt.get('short_reason') or 'ok'
            if returned and set(returned) <= earlier:
                outcome += ', cached only'
            lines.append(prefix + f"{receipt['origin']} {description} "
                         + f"requested/admitted {receipt['requested']}/{receipt['admitted']}, returned {returned_label}, "
                         + 'displayed ' + ('same' if shown == returned else id_list(shown)) + ', ' + outcome)
        for packet, ids in packets.items():
            supplied = {i for n, r in self.attempts if n == packet and isinstance(r, dict) for i in r['frame_ids']}
            carried = [i for i in ids if i not in supplied]
            if carried:
                lines.append(f'Packet {packet} carried comparison IDs {id_list(carried)}')
        return '\n'.join(lines) or 'None.'


def selector(q, fps, frames, history, lookups, budget, quota, feedback, correction_used):
    displayed = {i: frames[i]['seconds'] for h in history for i in h['frame_ids']}
    unseen = {i:t for i,t in lookups.returned_times.items() if i not in displayed}
    resources = (f"Remaining resources and action limits\n{contract.compact({k:v for k,v in budget.items() if k != 'packet_quota'})}\n"
                 f"Next packet allowance {quota} requested frames total. Correction used: {correction_used}. "
                 f"Current integer anchors = packet {history[-1]['packet']} displayed IDs.")
    if feedback:
        resources += '\nFinish check: ' + feedback
    decision = ('Choose 1–4 actions for SEARCH. Return {"decision":"FINISH"} or {"decision":"SEARCH","actions":[...]}.'
                if quota else 'No further retrieval is available. Return {"decision":"FINISH"} if sufficient '
                'or {"decision":"SEARCH"} if more evidence is needed.')
    return '\n\n'.join((question(q), f'Video metadata\n{q.video} | average native {fps:g} fps | AKS candidate grid 2 fps',
        'Displayed frames (ID@absolute_seconds)\n' + inventory(displayed),
        'Retrieved but undisplayed frames\n' + inventory(unseen), 'Observer outputs\n' + notes(history),
        'Retrieval history\n' + lookups.render(history), resources, 'Tools and decision\n' + menu(q, fps, True)
        + '\nIdentify the unresolved visual distinction. Check previous attempts and displayed times. Choose a tool, '
        'region and scale likely to supply the missing view. Repeat only if it can add discriminating evidence. '
        'Finish when evidence is sufficient or another feasible search has little expected benefit.\n' + decision))
