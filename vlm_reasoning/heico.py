"""Qwen3.5 HEICO-FOCUS zero-shot evaluation and answer-only LoRA SFT."""
import argparse
import gc
import hashlib
import json
import os
import tempfile
import time
from functools import partial
from importlib.metadata import version
from pathlib import Path

from .video import load_frames, window_reader
from .traces import format_trace

TRACKS = ('frame', 'segment', 'procedure')
STORAGE = Path('/data/horse/ws/suhu478b-VLM')


def configure_storage():
    # Compute nodes mount the repo read-only; keep runtime writes on workspace storage.
    for variable, relative in {
        'TMPDIR': 'tmp',
        'HF_HOME': 'huggingface',
        'HF_HUB_CACHE': 'huggingface/hub',
        'HUGGINGFACE_HUB_CACHE': 'huggingface/hub',
        'TRANSFORMERS_CACHE': 'huggingface/hub',
        'HF_DATASETS_CACHE': 'huggingface/datasets',
        'XDG_CACHE_HOME': 'cache',
        'TORCH_HOME': 'cache/torch',
        'WANDB_CACHE_DIR': 'cache/wandb',
        'WANDB_CONFIG_DIR': 'wandb/config',
        'WANDB_DATA_DIR': 'wandb/data',
    }.items():
        location = STORAGE / relative
        os.environ[variable] = str(location)
        location.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = os.environ['TMPDIR']


def seconds(timestamp):
    h, m, s = map(float, timestamp.split(':'))
    return h * 3600 + m * 60 + s


def read_rows(root, tracks, split, limit=0):
    import pandas as pd
    tables = []
    for track in dict.fromkeys(tracks):
        table = pd.read_parquet(root / 'data' / track / f'{split}.parquet')
        table['track'] = track
        table = table.sort_values(['video', 'timestamp_start', 'id'])
        tables.append(table.head(limit) if limit else table)
    table = pd.concat(tables, ignore_index=True)
    if table.empty or table.id.duplicated().any():
        raise ValueError('Expected nonempty annotations with unique question IDs')
    # Convert numpy scalars/arrays to ordinary JSON values once.
    return json.loads(table.to_json(orient='records'))


def prepare_inputs(row, processor, root, frames, training=False, thinking=False, selected=None):
    if training and thinking:
        raise ValueError('SFT uses answer-only targets; thinking is supported only for evaluation')
    import torch
    if selected is not None and (training or row['track'] == 'frame'):
        raise ValueError('Retrieval is only supported for segment/procedure evaluation')
    images, indices, timestamps = load_frames(
        root / 'videos' / row['video'], 1 if row['track'] == 'frame' else frames,
        start=seconds(row['timestamp_start']), end=seconds(row['timestamp_end']),
        **({'indices': selected['frame_indices']} if selected is not None else {}),
    )
    if selected is not None and (len(timestamps) != len(selected['frame_timestamps_seconds']) or any(
            abs(a - b) > 1e-6 for a, b in zip(timestamps, selected['frame_timestamps_seconds']))):
        raise ValueError('Selected timestamps differ from decoded video')
    messages = frame_messages(row['question'], images, timestamps, thinking)
    kwargs = dict(tokenize=True, enable_thinking=thinking, return_dict=True, return_tensors='pt')
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, **kwargs)
    if training:
        prefix = inputs['input_ids']
        messages.append({'role': 'assistant', 'content': str(row['answer'])})
        inputs = processor.apply_chat_template(messages, add_generation_prompt=False, **kwargs)
        n = prefix.shape[1]
        if not torch.equal(inputs['input_ids'][:, :n], prefix):
            raise ValueError('Training chat template does not preserve the inference prefix')
        labels = inputs['input_ids'].clone()
        labels[:, :n] = -100
        labels[inputs['attention_mask'] == 0] = -100
        inputs['labels'] = labels
    return inputs, dict(frame_indices=indices, frame_timestamps_seconds=timestamps)


def frame_messages(question, images, timestamps, thinking=False):
    """The baseline chat interface, also used with validated, cached native frames."""
    content = [{'type': 'text', 'text':
                'Surgical video frames in chronological order. Timestamps are absolute video times.\n'}]
    for image, timestamp in zip(images, timestamps, strict=True):
        t = round(timestamp)
        content.extend([
            {'type': 'text', 'text': f'[Frame {t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d}]\n'},
            {'type': 'image', 'image': image},
        ])
    instruction = ('Reason about the surgical frames. After thinking, give only the answer '
                   'in the format requested by the question, without a label or explanation.'
                   if thinking else 'Reply with only the answer in the requested format.')
    content.append({'type': 'text', 'text': f'{question}\n{instruction}'})
    return [{'role': 'user', 'content': content}]


def collate(rows, processor, root, frames):
    # A fixed microbatch of one avoids padding large multimodal sequences.
    if len(rows) != 1:
        raise ValueError('HEICO uses a microbatch of one; increase gradient accumulation instead')
    return prepare_inputs(rows[0], processor, root, frames, training=True)[0]


def add_lora(model, scope='vision'):
    """Adapt selected transformer blocks; save the full visual merger when training vision."""
    import torch
    from peft import LoraConfig, get_peft_model
    if scope not in ('language', 'vision', 'all'):
        raise ValueError(f'Unknown training scope: {scope}')
    prefixes = []
    if scope in ('vision', 'all'):
        prefixes.append('model.visual.blocks.')
    if scope in ('language', 'all'):
        prefixes.append('model.language_model.')
    targets = []
    for prefix in prefixes:
        matching = [name for name, module in model.named_modules()
                    if name.startswith(prefix) and isinstance(module, torch.nn.Linear)]
        if not matching:
            raise ValueError(f'No Qwen linear layers found under {prefix}')
        targets.extend(matching)
    modules_to_save = None
    if scope in ('vision', 'all'):
        # PEFT must save the trained merger together with the low-rank weights.
        model.get_submodule('model.visual.merger')
        modules_to_save = ['model.visual.merger']
    model = get_peft_model(model, LoraConfig(
        task_type='CAUSAL_LM', target_modules=targets, modules_to_save=modules_to_save,
        r=16, lora_alpha=32, lora_dropout=0.05,
    ))
    if modules_to_save:
        # Keep master weights in FP32; Trainer autocasts computation to BF16.
        model.get_base_model().model.visual.merger.modules_to_save['default'].float()
    return model


def train(args, rows, model, processor, config):
    import torch
    import wandb
    from transformers import Trainer, TrainingArguments
    model = add_lora(model, args.train_scope)
    model.config.use_cache = False
    model.print_trainable_parameters()
    trainable = {name: p.numel() for name, p in model.named_parameters() if p.requires_grad}
    (args.output / 'trainable_parameters.json').write_text(json.dumps(dict(
        scope=args.train_scope, total=sum(trainable.values()), parameters=trainable,
    ), indent=2))
    # Use a lower learning rate for full merger updates.
    groups = []
    for merger, lr in ((False, args.lr), (True, args.projector_lr)):
        parameters = [p for name, p in model.named_parameters()
                      if p.requires_grad and ('.modules_to_save.' in name) == merger]
        if parameters:
            groups.append(dict(params=parameters, lr=lr))
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.0)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.output), num_train_epochs=args.epochs,
            learning_rate=args.lr, per_device_train_batch_size=1,
            gradient_accumulation_steps=args.grad_accum, bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant': False},
            remove_unused_columns=False, dataloader_num_workers=0,
            save_strategy='no', logging_steps=1,
            report_to='none' if args.wandb_mode == 'disabled' else 'wandb', seed=args.seed,
            optim='adamw_torch',
        ),
        train_dataset=rows,
        optimizers=(optimizer, None),
        data_collator=partial(collate, processor=processor, root=args.data, frames=args.frames),
    )
    with wandb.init(
        project='heico', name=f'{args.output.parent.name}/{args.output.name}-{args.train_scope}',
        config=json.loads(json.dumps(dict(config, trainable_parameters=sum(trainable.values())), default=str)),
        mode=args.wandb_mode, dir=str(args.output.resolve()),
    ) as run:
        result = trainer.train()
        trainer.save_model(str(args.output / 'adapter'))
        processor.save_pretrained(args.output / 'adapter')
        trainer.save_metrics('train', result.metrics)
        run.summary.update(result.metrics)


def split_output(raw, thinking):
    """The thinking prompt already contains <think>; require its closing delimiter."""
    if not thinking:
        return '', raw.rsplit('</think>', 1)[-1].strip(), None
    reasoning, separator, answer = raw.partition('</think>')
    reasoning = reasoning.removeprefix('<think>').strip()
    return reasoning, answer.strip() if separator else '', bool(separator)


def select_questions(rows, path):
    """Select a fixed, ordered shard without changing the dataset's ordering."""
    ids = json.loads(path.read_text())
    available = {str(row['id']): row for row in rows}
    if not ids or len(ids) != len(set(ids)) or any(qid not in available for qid in ids):
        raise ValueError(f'Invalid question manifest: {path}')
    return [available[qid] for qid in ids]


def prediction_seed(seed, question_id):
    # Sampling must not depend on how many earlier questions a retry skips.
    digest = hashlib.sha256(f'{seed}:{question_id}'.encode()).digest()
    return int.from_bytes(digest[:4], 'big')


def completed_predictions(path, rows, repair=False):
    """Validate an ordered prefix; optionally remove only a torn final JSONL record."""
    completed = []
    if not path.exists():
        return completed
    with path.open('r+b' if repair else 'rb') as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if repair and not line.endswith(b'\n') and not stream.read(1):
                    stream.seek(start)
                    stream.truncate()
                    break
                raise ValueError(f'Corrupt prediction at byte {start}: {path}') from None
            i = len(completed)
            if (i >= len(rows) or str(record.get('question_id')) != str(rows[i]['id'])
                    or any(record.get(key) != value for key, value in rows[i].items())
                    or not all(key in record for key in ('prediction', 'raw_output', 'latency'))):
                raise ValueError(f'Unexpected, duplicate, or out-of-order prediction: {path}, record {i}')
            completed.append(record)
            if not line.endswith(b'\n'):
                if not repair:
                    raise ValueError(f'Unterminated prediction: {path}')
                stream.write(b'\n')
    return completed


def prepare_run_output(args, config):
    """Resume only when the complete saved configuration still matches."""
    config = json.loads(json.dumps(config, default=str))
    args.output.mkdir(parents=True, exist_ok=args.resume)
    path = args.output / 'config.json'
    if path.exists():
        saved = json.loads(path.read_text())
        saved.setdefault('selection_manifest', None)  # Pre-retrieval uniform runs.
        saved.setdefault('eval_split', 'test')
        if {k: v for k, v in saved.items() if k != 'resume'} != {
                k: v for k, v in config.items() if k != 'resume'}:
            raise ValueError(f'Resume configuration differs: {path}')
    else:
        if any(args.output.iterdir()):
            raise ValueError(f'Cannot resume outputs without config.json: {args.output}')
        temporary = args.output / 'config.json.tmp'
        temporary.write_text(json.dumps(config, indent=2))
        temporary.replace(path)


def predict(args, rows, model, processor, selection_manifest=None):
    import torch
    from transformers import set_seed
    from .decoding import generation_kwargs, input_metrics
    gpu_devices = list(range(torch.cuda.device_count()))
    saved = completed_predictions(args.output / 'predictions.jsonl', rows, repair=True) if args.resume else []
    model.eval()
    with (args.output / 'predictions.jsonl').open('a' if args.resume else 'x') as stream, \
            (args.output / 'traces.txt').open('w' if args.resume else 'x', encoding='utf-8') as traces, torch.inference_mode():
        for record in saved:
            traces.write(format_trace(record))
        for i, row in enumerate(rows[len(saved):], len(saved) + 1):
            if args.question_ids:
                set_seed(prediction_seed(args.seed, row['id']))
            for device in gpu_devices:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            selected = (selection_manifest['selections'][str(row['id'])]
                        if selection_manifest is not None and row['track'] != 'frame' else None)
            inputs, metadata = prepare_inputs(row, processor, args.data, args.frames, thinking=args.thinking,
                                              **({'selected': selected} if selected is not None else {}))
            if selected is not None:
                metadata['retrieval'] = {k: v for k, v in selected.items()
                                         if k not in ('request', 'frame_indices', 'frame_timestamps_seconds')}
                metadata['selection'] = selection_manifest['config']['selection']
            if isinstance(getattr(model.config, 'image_token_id', None), int):
                metadata.update(input_metrics(inputs, model.config))
            metadata['sampled_frames'] = len(metadata.get('frame_indices', []))
            inputs = inputs.to(model.device)
            for device in gpu_devices:
                torch.cuda.synchronize(device)
            generation_start = time.perf_counter()
            metadata['preprocess_seconds'] = generation_start - start
            output = model.generate(
                **inputs, **generation_kwargs(args, inputs['input_ids'].shape[1]))
            for device in gpu_devices:
                torch.cuda.synchronize(device)
            metadata['generation_seconds'] = time.perf_counter() - generation_start
            if gpu_devices:
                metadata['peak_gpu_allocated_gib'] = max(
                    torch.cuda.max_memory_allocated(device) / 2**30 for device in gpu_devices)
            tokens = output[0, inputs['input_ids'].shape[1]:]
            raw = processor.decode(tokens, skip_special_tokens=True)
            reasoning, prediction, thinking_complete = split_output(raw, args.thinking)
            latency = time.perf_counter() - start
            metadata['selection_plus_inference_seconds'] = latency + (
                selected['selection_seconds'] if selected is not None else 0)
            record = dict(row, dataset='heico-focus', question_id=str(row['id']), video_id=row['video'],
                          thinking=args.thinking, reasoning=reasoning, thinking_complete=thinking_complete,
                          raw_output=raw, prediction=prediction,
                          latency=latency, generated_tokens=len(tokens),
                          hit_token_limit=len(tokens) >= args.max_new_tokens, **metadata)
            stream.write(json.dumps(record) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
            traces.write(format_trace(record))
            traces.flush()
            print(f'{i}/{len(rows)} {row["track"]} question={row["id"]}', flush=True)
            del inputs, output, tokens


def score(args):
    import torch
    from focus import Evaluator, FocusDataset, Response
    rows = [json.loads(line) for line in (args.output / 'predictions.jsonl').read_text().splitlines()]
    evaluator = Evaluator(seed=args.seed, judge_kwargs={
        'model_name': args.judge_model, 'device': 'cuda:0' if torch.cuda.is_available() else 'cpu',
    })
    summaries = {}
    for track in args.tracks:
        selected = [row for row in rows if row['track'] == track]
        if not selected:
            raise ValueError(f'No saved predictions for track {track}')
        requests, references, responses = [], [], []
        for row in selected:
            # Pinned FOCUS parser supplies the official duration-dependent time tolerance.
            request, reference = FocusDataset._parse_row(row)
            reference.ood = bool(row['ood'])  # Upstream 0.4.0 parser omits this field.
            requests.append(request)
            references.append(reference)
            responses.append(Response(qID=request.qID, content=row['prediction'], latency=row['latency']))
        results, summary = evaluator.run(requests, references, responses, output_dir=args.output / track)
        # Descriptive timing across all questions, independent of correctness.
        overall = summary['level'].eq('overall')
        summary.loc[overall, 'latency_mean_seconds'] = results['latency'].mean()
        summary.loc[overall, 'latency_std_seconds'] = results['latency'].std(ddof=0)
        summary.to_csv(args.output / track / 'summary.csv', index=False)
        summaries[track] = json.loads(summary.to_json(orient='records'))
        print(track, summary.to_string(index=False), sep='\n', flush=True)
    result = dict(tracks=summaries, evaluator_version=version('orena-focus'),
                  judge_model=args.judge_model, seed=args.seed, latency_limit=None)
    (args.output / 'summary.json').write_text(json.dumps(result, indent=2))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['eval', 'train', 'score'])
    p.add_argument('--tracks', nargs='+', choices=TRACKS, default=list(TRACKS))
    p.add_argument('--data', type=Path, default=STORAGE / 'data_heico-focus')
    p.add_argument('--model', default=str(STORAGE / 'models/Qwen3.5-9B'))
    p.add_argument('--adapter', type=Path, help='Load an SFT adapter for evaluation')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--question-ids', type=Path, help='Evaluation shard: ordered JSON list of question IDs')
    p.add_argument('--resume', action='store_true', help='Resume evaluation with identical settings')
    p.add_argument('--skip-score', action='store_true', help='Generate only; score after merging all shards')
    p.add_argument('--frames', type=int, default=32)
    p.add_argument('--selection-manifest', type=Path,
                   help='Offline AKS selections for segment/procedure evaluation; omit for uniform sampling')
    p.add_argument('--eval-split', choices=['train', 'test'], default='test',
                   help='Evaluation inputs; train permits development pilots without training weights')
    p.add_argument('--thinking', action='store_true', help='Enable reasoning during evaluation only')
    p.add_argument('--max-new-tokens', type=int, default=None,
                   help='Reasoning plus answer budget: default 32768 with thinking, otherwise 256')
    p.add_argument('--decoding', choices=['greedy', 'sample'], default='greedy')
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--top-p', type=float, default=0.95)
    p.add_argument('--top-k', type=int, default=20)
    p.add_argument('--presence-penalty', type=float, default=None,
                   help='Default: 1.5 for sampling, 0 for greedy; applies to generated tokens')
    p.add_argument('--train-scope', choices=['language', 'vision', 'all'],
                   help='Training only; default vision: vision-block LoRA + full merger, frozen LLM. '
                        'all adds language LoRA; language reproduces the earlier baseline')
    p.add_argument('--projector-lr', type=float, default=1e-5,
                   help='Learning rate for the full merger in vision/all training')
    p.add_argument('--epochs', type=float, default=1)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--grad-accum', type=int, default=16)
    p.add_argument('--wandb-mode', choices=['online', 'offline', 'disabled'],
                   default=os.environ.get('WANDB_MODE', 'online'),
                   help='Training logging to project heico (default: WANDB_MODE or online)')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--limit', type=int, default=0, help='Smoke run: first N questions per selected track')
    p.add_argument('--judge-model', default='Qwen/Qwen3.5-4B', help='FOCUS judge ID or local model path')
    args = p.parse_args(argv)
    args.tracks = list(dict.fromkeys(args.tracks))
    if args.selection_manifest and args.mode != 'eval':
        p.error('--selection-manifest is evaluation-only')
    if args.eval_split != 'test' and args.mode != 'eval':
        p.error('--eval-split is evaluation-only')
    if (args.question_ids or args.resume or args.skip_score) and args.mode != 'eval':
        p.error('--question-ids, --resume, and --skip-score are evaluation-only')
    if args.question_ids and not args.skip_score:
        p.error('Shards require --skip-score; score the merged predictions instead')
    if args.mode == 'train':
        args.train_scope = args.train_scope or 'vision'
    elif args.train_scope is not None:
        p.error('--train-scope is only used with train; evaluation restores scope from the adapter')
    if args.thinking and args.mode != 'eval':
        p.error('--thinking is only used with eval; SFT retains answer-only targets')
    if args.max_new_tokens is None:
        args.max_new_tokens = 32768 if args.thinking else 256
    if args.presence_penalty is None:
        args.presence_penalty = 1.5 if args.decoding == 'sample' else 0.0
    if not (args.temperature > 0 and 0 < args.top_p <= 1 and args.top_k >= 0
            and -2 <= args.presence_penalty <= 2):
        p.error('Invalid sampling settings')
    if min(args.frames, args.max_new_tokens, args.epochs, args.lr, args.projector_lr, args.grad_accum) <= 0 or args.limit < 0:
        p.error('Frame/token/training settings must be positive; limit must be nonnegative')
    if args.adapter and args.mode != 'eval':
        p.error('--adapter is only used with eval')
    return args


def main(argv=None):
    args = parse_args(argv)
    configure_storage()
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, set_seed
    set_seed(args.seed)
    if args.mode == 'score':
        score(args)
        return
    split = 'train' if args.mode == 'train' else args.eval_split
    rows = read_rows(args.data, args.tracks, split, args.limit)
    if args.question_ids:
        rows = select_questions(rows, args.question_ids)
    for video in {row['video'] for row in rows}:
        if not (args.data / 'videos' / video).is_file():
            raise FileNotFoundError(args.data / 'videos' / video)
    config = dict(vars(args), split=split, questions=len(rows),
                  max_image_side=448, lora_rank=16, lora_alpha=32,
                  versions={p: version(p) for p in ('torch', 'transformers', 'peft', 'orena-focus')},
                  annotation_sha256={track: hashlib.sha256(
                      (args.data / 'data' / track / f'{split}.parquet').read_bytes()).hexdigest()
                      for track in args.tracks})
    if args.question_ids:
        config.update(question_ids_sha256=hashlib.sha256(args.question_ids.read_bytes()).hexdigest(),
                      prediction_seed_policy='sha256(seed:question_id)-uint32')
    selection_manifest = None
    if args.selection_manifest:
        from .retrieval import load_manifest, sha256
        selection_manifest = load_manifest(args.selection_manifest, rows, args.data, args.frames)
        config.update(selection_manifest_sha256=sha256(args.selection_manifest),
                      retrieval=selection_manifest['config'])
    prepare_run_output(args, config)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True, attn_implementation='sdpa',
        device_map={'': 0} if args.mode == 'train' else 'auto',
    )
    if args.mode == 'train':
        train(args, rows, model, processor, config)
    else:
        if args.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, args.adapter)
        predict(args, rows, model, processor, selection_manifest=selection_manifest)
    if args.mode == 'eval':
        del model, processor
        window_reader.cache_clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not args.skip_score:
            score(args)


if __name__ == '__main__':
    main()
