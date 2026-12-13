"""Execute one fresh trajectory or one unchanged greedy baseline."""
from dataclasses import asdict
from importlib.metadata import version
import hashlib
import os
from pathlib import Path
import platform
import subprocess
from types import SimpleNamespace

from .io import ROOT, assets, baseline_row, check_hash, profile, read, save
from vlm_reasoning.agent_tools import Request


def source_identity():
    """Fingerprint the bytes that execute, including local edits after handoff."""
    files = sorted(p for folder in ('vlm_reasoning', 'analysis', 'handoff')
                   for p in (ROOT / folder).glob('*.py'))
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(ROOT)).encode() + b'\0')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def worker_env(a):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=os.pathsep.join(map(str, (ROOT, a['surgvlp']))))
    for key, name in [('hf_cache', 'HF_HOME'), ('torch_cache', 'TORCH_HOME')]:
        if key in a:
            env[name] = str(a[key])
    return env


def retrieval_command(stage, paths, request_path, output=None):
    a = assets(paths)
    argv = [a['retrieval_python'], '-m', 'handoff.worker', stage, paths.absolute(), request_path.absolute()]
    if output:
        argv.extend(['--output', output.absolute()])
    subprocess.run(argv, cwd=ROOT, env=worker_env(a), check=True)


def trajectory(output, request, backend, model, fps, config):
    from analysis.adaptive_verify import verify_run
    from vlm_reasoning.adaptive_controller import Budget, M5Trajectory
    from vlm_reasoning.agent_controller import JsonlSink
    with JsonlSink(output / 'events.jsonl') as sink:
        pred = M5Trajectory(request, output.name, backend, model, sink, budget=Budget(**config['budget']),
                            native_fps=fps, prompt_profile=config['prompt_profile']).run()
    with JsonlSink(output / 'predictions.jsonl') as sink:
        sink(pred)
    save(output / 'trace_verification.json', verify_run(output))
    return pred


def run(args):
    # Frozen NII model loader settings. Retrieval cache provisioning happens during indexing.
    os.environ.update(HF_HUB_OFFLINE='1', USE_HUB_KERNELS='NO', DISABLE_KERNEL_MAPPING='1')
    import torch
    from transformers import set_seed
    from vlm_reasoning import heico, retrieval
    from vlm_reasoning.adaptive_tools import AdaptiveWorker
    from vlm_reasoning.agent_qwen import QwenModel
    from vlm_reasoning.video import window_reader

    q = Request.from_json(read(args.request))
    a = assets(args.assets)
    config = profile(args.model)
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Select one GPU with CUDA_VISIBLE_DEVICES')
    model_dir, adapter = a[args.model], a[args.model + '-adapter']
    for name, digest in config['weights'].items():
        check_hash(model_dir / name, digest)
    check_hash(adapter / 'adapter_model.safetensors', config['adapter_sha256'])
    out = args.output.absolute()
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'requests.json', [asdict(q)])
    actual = dict(method=args.method, assets={k:str(v) for k,v in a.items()}, python=platform.python_version(),
                  gpu=torch.cuda.get_device_name(), versions={p:version(p) for p in config['versions']},
                  runtime_sha256=source_identity())
    if args.method != 'uniform':
        index = retrieval.index_path(a['index'], q.video)
        actual.update(index=str(index), index_sha256=retrieval.sha256(index))
    save(out / 'config.json', dict(config, execution=actual, frames=config['budget']['unique'] if args.method=='m5' else 64,
                                   prompt_profile=config['prompt_profile'] if args.method=='m5' else None))
    set_seed(config['seed'])
    if args.method == 'm5':
        argv = list(map(str, [a['retrieval_python'], '-m', 'vlm_reasoning.agent_retrieval', '--data', a['data'],
                              '--index', a['index'], '--encoder-config', a['surgvlp']/'tests/config_peskavlp.py',
                              '--checkpoint', a['peska'], '--adaptive']))
        fps = window_reader(a['data'] / 'videos' / q.video).get_avg_fps()
        with (out / 'worker.stderr').open('x') as log, AdaptiveWorker(
                argv, worker_env(a), log, startup_timeout=600) as backend:
            model = QwenModel.load(model_dir, adapter, a['data'])
            pred = trajectory(out, q, backend, model, fps, config)
        if pred['final_error']:
            raise RuntimeError(f"Recorded final generation error: {pred['final_error']}")
    else:
        row = baseline_row(q)
        selection = None
        if args.method == 'aks':
            path = out / 'selection.json'
            retrieval_command('select', args.assets, args.request, path)
            selection = retrieval.load_manifest(path, [row], a['data'], 64)
        model = QwenModel.load(model_dir, adapter, a['data'])
        opts = SimpleNamespace(data=a['data'], output=out, frames=64, thinking=False, decoding='greedy',
                               max_new_tokens=config['final_tokens'], presence_penalty=0.0, seed=config['seed'],
                               question_ids=True, resume=False)
        heico.predict(opts, [row], model.model, model.processor, selection)
    print(out / 'predictions.jsonl')
