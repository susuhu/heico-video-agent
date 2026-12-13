"""Resident frame-SFT Qwen adapter for M3; baseline inference is unchanged."""
import hashlib
import time
from types import SimpleNamespace

from .provisional_qa import ProvisionalPrompt
from .agent_concise import VisualPrompt
from .agent_time import TimeValue, format_time, seconds_number
from .video import load_frames


class QwenModel:
    def __init__(self, model, processor, data):
        self.model, self.processor, self.data = model, processor, data
        self.model.eval()
        self.cache = {}
        self.video = None
        self.grammar_compiler = None

    @classmethod
    def load(cls, model_path, adapter_path, data):
        # Same checkpoint/loading/precision/attention implementation as heico.main.
        import torch
        from peft import PeftModel
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, dtype=torch.bfloat16, local_files_only=True,
            attn_implementation='sdpa', device_map='auto')
        model = PeftModel.from_pretrained(model, adapter_path)
        return cls(model, processor, data)

    def prepare(self, request, frames, instruction):
        from .decoding import input_metrics
        started = time.monotonic()
        if self.video != request.video:
            self.cache = {}
            self.video = request.video
        # Bound decoding cache to the current question's acquired union; final
        # images reuse identical pixels, but every model presentation is charged.
        current_key = (request.question_id, request.video)
        if getattr(self, 'request_key', None) != current_key:
            self.cache = {}
            self.request_key = current_key
        missing = [f for f in frames if f['id'] not in self.cache]
        decode_start = time.monotonic()
        if missing:
            images, ids, times = load_frames(self.data / 'videos' / request.video, len(missing),
                                            start=request.start, end=request.end,
                                            indices=[f['id'] for f in missing])
            for image, fid, seconds, frame in zip(images, ids, times, missing, strict=True):
                if abs(seconds-frame['seconds']) > 1e-6:
                    raise ValueError('Native frame timestamp differs from retrieval')
                self.cache[fid] = (image, seconds)
        decode_seconds = time.monotonic() - decode_start
        content = []
        if isinstance(instruction, VisualPrompt):
            content.append({'type': 'text', 'text': instruction.before_images + '\n'})
            instruction = instruction.after_images
        elif frames:
            content.append({'type': 'text', 'text': 'Surgical frames in chronological order; all times are absolute video seconds.\n'})
        saved = list(content)
        for frame in frames:
            image, seconds = self.cache[frame['id']]
            if abs(seconds-frame['seconds']) > 1e-6:
                raise ValueError('Cached timestamp mismatch')
            label = {'type': 'text', 'text': f"[Frame id={frame['id']} absolute_seconds={seconds}]\n"}
            content.extend([label, {'type': 'image', 'image': image}])
            saved.extend([label, dict(type='image', video=request.video, frame_id=frame['id'],
                                     seconds=seconds, display_time=format_time(TimeValue('timestamp', seconds)),
                                     size=list(image.size), pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest())])
        content.append({'type': 'text', 'text': instruction})
        saved.append(content[-1])
        if instruction is None or isinstance(instruction, ProvisionalPrompt):
            from .heico import frame_messages
            images, times = zip(*(self.cache[f['id']] for f in frames), strict=True)
            content = frame_messages(request.question, images, times)[0]['content']
            if isinstance(instruction, ProvisionalPrompt):
                content[-1] = dict(type='text', text=instruction.last_text)
                if instruction.seconds_labels:
                    for index, frame in enumerate(frames):
                        content[1 + 2 * index]['text'] = f"[Frame {seconds_number(frame['seconds'])} s]\n"
            references = iter(item for item in saved if item['type'] == 'image')
            saved = [next(references) if item['type'] == 'image' else item for item in content]
        inputs = self.processor.apply_chat_template([{'role': 'user', 'content': content}],
            tokenize=True, enable_thinking=False, return_dict=True, return_tensors='pt', add_generation_prompt=True)
        metrics = input_metrics(inputs, self.model.config)
        # Record exact token IDs, image identities and hashes of every tensor.
        # Pixel tensors are reconstructable from source media + processor snapshot.
        tensors = {}
        for key, tensor in inputs.items():
            raw = tensor.detach().cpu().contiguous().numpy().tobytes()
            tensors[key] = dict(shape=list(tensor.shape), dtype=str(tensor.dtype), sha256=hashlib.sha256(raw).hexdigest())
        record = dict(messages=[{'role': 'user', 'content': saved}],
                      input_ids=inputs['input_ids'].tolist(), tensors=tensors,
                      image_grid_thw=inputs['image_grid_thw'].tolist() if frames else [],
                      enable_thinking=False, preprocessing_seconds=time.monotonic()-started,
                      decoded_frames=len(missing), decode_seconds=decode_seconds,
                      decoding='greedy', presence_penalty=0)
        return SimpleNamespace(tensors=inputs, inputs=record, metrics=metrics)

    def _grammar_processor(self, schema=None, *, regex=None, **compile_options):
        import xgrammar
        from xgrammar.contrib.hf import LogitsProcessor

        if self.grammar_compiler is None:
            tokenizer = self.processor.tokenizer
            vocab_size = self.model.config.get_text_config().vocab_size
            info = xgrammar.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size,
                stop_token_ids=self.model.generation_config.eos_token_id)
            # HF drops special tokens when decoding. Some (e.g. Qwen's chat-end
            # marker) otherwise look like ordinary characters inside a JSON string.
            vocab = info.decoded_vocab
            stops = info.stop_token_ids
            for token_id, token in tokenizer.added_tokens_decoder.items():
                if token.special and token_id < vocab_size and token_id not in stops:
                    vocab[token_id] = b''
            info = xgrammar.TokenizerInfo(vocab, stop_token_ids=stops, add_prefix_space=info.add_prefix_space)
            # Frame allowlists vary per inspection. Bound the native compiled-grammar cache.
            self.grammar_compiler = xgrammar.GrammarCompiler(info, cache_limit_bytes=128 * 1024**2)
        if regex is None:
            compiled = self.grammar_compiler.compile_json_schema(schema, **compile_options)
        else:
            compiled = self.grammar_compiler.compile_regex(regex)
        return LogitsProcessor(compiled)

    def generate(self, prepared, max_tokens, timeout, seed):
        import torch
        from transformers import set_seed
        from .decoding import generation_kwargs
        started = time.monotonic()
        set_seed(seed)
        devices = list(range(torch.cuda.device_count()))
        for device in devices:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        inputs = prepared.tensors.to(self.model.device)
        for device in devices:
            torch.cuda.synchronize(device)
        args = SimpleNamespace(decoding='greedy', max_new_tokens=max_tokens, presence_penalty=0)
        length = inputs['input_ids'].shape[1]
        kwargs = generation_kwargs(args, length)
        details = {}
        grammar = prepared.inputs.get('output_grammar')
        if grammar is not None:
            setup_start = time.monotonic()
            kwargs['logits_processor'] = [self._grammar_processor(
                grammar.get('schema'), regex=grammar.get('regex'), **grammar.get('compile_options', {}))]
            details['grammar_sha256'] = grammar['sha256']
            details['grammar_setup_seconds'] = time.monotonic() - setup_start
        generation_start = time.monotonic()
        time_left = timeout - (generation_start - started)
        if grammar is not None and time_left <= 0:
            # Setup used the call's time budget. Return the exact empty completion.
            output = inputs['input_ids']
        else:
            with torch.inference_mode():
                output = self.model.generate(**inputs, **kwargs, max_time=max(.001, time_left))
        for device in devices:
            torch.cuda.synchronize(device)
        tokens = output[0, length:]
        raw = self.processor.decode(tokens, skip_special_tokens=True)
        elapsed = time.monotonic()-started
        metrics = dict(input_tokens=prepared.metrics['input_tokens'], visual_tokens=prepared.metrics['visual_tokens'],
                       output_tokens=len(tokens), elapsed_seconds=elapsed,
                       peak_memory_bytes=max((torch.cuda.max_memory_allocated(d) for d in devices), default=None))
        details.update(hit_token_limit=len(tokens) >= max_tokens, timed_out=elapsed >= timeout,
                       output_token_ids=tokens.tolist(), generation_seconds=time.monotonic()-generation_start)
        return raw, metrics, details
