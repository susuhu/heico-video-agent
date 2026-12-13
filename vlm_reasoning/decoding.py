"""Generation settings and an output-only additive presence penalty."""
from transformers import LogitsProcessor, LogitsProcessorList


class OutputPresencePenalty(LogitsProcessor):
    def __init__(self, prompt_length, penalty):
        self.prompt_length = prompt_length
        self.penalty = penalty

    def __call__(self, input_ids, scores):
        scores = scores.clone()
        for batch in range(input_ids.shape[0]):
            seen = input_ids[batch, self.prompt_length:].unique()
            scores[batch, seen] -= self.penalty
        return scores


def generation_kwargs(args, prompt_length):
    kwargs = dict(do_sample=args.decoding == 'sample', max_new_tokens=args.max_new_tokens,
                  repetition_penalty=1.0)
    if kwargs['do_sample']:
        kwargs.update(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, min_p=0.0)
    if args.presence_penalty:
        kwargs['logits_processor'] = LogitsProcessorList([
            OutputPresencePenalty(prompt_length, args.presence_penalty)
        ])
    return kwargs


def input_metrics(inputs, model_config):
    ids = inputs['input_ids']
    mask = inputs.get('attention_mask')
    valid = mask.bool() if mask is not None else (ids == ids)
    visual = ids == model_config.image_token_id
    if getattr(model_config, 'video_token_id', None) is not None:
        visual |= ids == model_config.video_token_id
    total = int(valid.sum().item())
    visual_count = int((visual & valid).sum().item())
    return dict(input_tokens=total, visual_tokens=visual_count,
                nonvisual_input_tokens=total - visual_count)
