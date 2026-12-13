"""Question-local, accepted inspection claims for the M3.4 handoff."""
import json


class InspectionHistory:
    def __init__(self, *, repaired=True):
        self.repaired = repaired
        self.claims = []
        self.absolute_seconds = {}
        self.latest_start = 0
        self.needs = []

    def accept(self, inspection, frames):
        """Call only after the controller validates the entire inspection."""
        self.latest_start = len(self.claims)
        for observation in inspection['observations']:
            ids = observation['frame_ids']
            self.claims.append(dict(frame_ids=list(ids), text=observation['text']))
            self.absolute_seconds.update((i, frames[i]['seconds']) for i in ids)
        self.needs = inspection['unresolved_needs']

    def prepare(self, model, request, frames, instruction, input_limit, *, kind='inspect'):
        if not self.claims and not (self.repaired and kind == 'inspect'):
            return model.prepare(request, frames, instruction)
        prefix, delimiter, payload = instruction.partition('\nREQUEST CONTEXT:\n')
        context = json.loads(payload)
        claims = self.claims
        if self.repaired and kind == 'inspect':
            context['allowed_current_frame_ids'] = [frame['id'] for frame in frames]
            note = ('Report what is visible in the current images. For each new observation, use frame_ids '
                    'with a list drawn only from allowed_current_frame_ids, even for one image. '
                    'Earlier findings and needs guide what to inspect.')
        elif self.repaired:
            note = ('Earlier findings are unverified model claims. Check them against their cited images '
                    'in the chronological union when answering.')
        else:
            # Reproduce the original M3.4 wire format only when explicitly selected.
            claims = [dict(text=claim['text'], citations=[
                dict(frame_id=i, absolute_seconds=self.absolute_seconds[i]) for i in claim['frame_ids']
            ]) for claim in self.claims]
            note = ('Earlier findings are unverified model claims. Check them against '
                    'the supplied images and disagree when warranted.')
        context.update(history_note=note, unresolved_needs=self.needs)
        # Keep the existing 12-observation bound. Trim only older findings if
        # the measured multimodal input still exceeds the available tokens.
        first = max(0, len(self.claims) - 12)
        preprocessing = 0.
        decoded = 0
        while True:
            context['previous_observations'] = claims[first:]
            if self.repaired:
                context['history_absolute_seconds'] = {
                    i: self.absolute_seconds[i] for claim in self.claims[first:] for i in claim['frame_ids']}
            prepared = model.prepare(request, frames, prefix + delimiter + json.dumps(context))
            preprocessing += prepared.inputs.get('preprocessing_seconds', 0.)
            decoded += prepared.inputs.get('decoded_frames', 0)
            if prepared.metrics['input_tokens'] <= input_limit or first == self.latest_start:
                break
            first += 1
        if 'preprocessing_seconds' in prepared.inputs:
            prepared.inputs.update(preprocessing_seconds=preprocessing, decoded_frames=decoded)
        if first:
            prepared.inputs['omitted_observations'] = claims[:first]
        # The caller rejects an oversized latest inspection before generation.
        return prepared
