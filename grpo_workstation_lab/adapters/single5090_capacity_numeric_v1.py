"""Opt-in numeric capacity observations; no policy/adapter density witness."""
import hashlib
import importlib.abc
import importlib.machinery
import json
import math
import os
from pathlib import Path
import sys
import time
from functools import wraps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'grpo_workstation_lab/experiments/SINGLE5090CAPACITY32KV1'
UNIT = 'grpo-lab-single5090capacity32kv1.service'
TARGET = 'vllm.v1.worker.gpu.model_runner'
_sequence = 0


def peak_free_bound(free, reserved, peak_reserved):
    return free - max(0, peak_reserved - reserved)


def request_body():
    return {'model': 'gemma-4-31b-it-qat-w4a16-ct', 'prompt': [2] + [235] * 32759,
        'n': 1, 'max_tokens': 8, 'ignore_eos': True, 'temperature': 1, 'top_p': 1,
        'top_k': 0, 'min_p': 0, 'presence_penalty': 0, 'frequency_penalty': 0,
        'repetition_penalty': 1, 'logprobs': 0, 'seed': 42, 'stream': False,
        'return_token_ids': True}


def verify_response(response, body):
    choices = response['choices']
    if len(choices) != 1 or choices[0]['index'] != 0 or response['model'] != body['model']:
        raise ValueError('Exact one numeric completion required')
    choice = choices[0]
    ids = choice['token_ids']; scores = choice['logprobs']['token_logprobs']
    if (choice['prompt_token_ids'] != body['prompt'] or len(ids) != 8
        or any(type(x) is not int or not 0 <= x < 262144 for x in ids)
        or len(scores) != 8 or any(type(x) not in (int, float) or not math.isfinite(x) for x in scores)
        or choice['finish_reason'] != 'length'
        or any(response['usage'].get(k) != v for k, v in
            {'prompt_tokens': 32760, 'completion_tokens': 8, 'total_tokens': 32768}.items())):
        raise ValueError('Actual exact32760P/8T finite raw HTTP capacity differs')
    return {'input_tokens': 32760, 'output_tokens': 8, 'combined_tokens': 32768,
        'finite_HTTP_logprobs': True, 'usage': response['usage'], 'finish_reason': choice['finish_reason']}


def record(runner, phase):
    import torch
    global _sequence
    torch.cuda.synchronize()
    device = torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(device)
    allocated, reserved = torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
    peak_allocated, peak_reserved = torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)
    row = {'schema_version': 1, 'phase': phase, 'sequence': _sequence, 'time_ns': time.time_ns(),
        'resident_pid': os.getpid(), 'invocation_id': os.environ['INVOCATION_ID'],
        'physical_gpu_index': 1, 'visible_cuda_device': device,
        'torch_device_uuid_diagnostic': str(getattr(torch.cuda.get_device_properties(device), 'uuid', 'unavailable')),
        'free_bytes': free, 'total_bytes': total, 'allocated_bytes': allocated, 'reserved_bytes': reserved,
        'peak_allocated_bytes': peak_allocated, 'peak_reserved_bytes': peak_reserved,
        'conservative_free_at_peak_reserved_bytes': peak_free_bound(free, reserved, peak_reserved),
        'reserve_bytes': 2 * 2**30, 'policy_density_qualified': False, 'optimizer_admission': False}
    if phase == 'load_model':
        text = runner.model.language_model.model
        row.update(text_start_layer=text.start_layer, text_end_layer=text.end_layer,
            layer_count=len(text.layers), loaded_lora_adapter_ids=sorted(runner.lora_manager.list_adapters()),
            model_class=type(runner.model).__name__, runner_class=type(runner).__name__,
            requires_grad_parameter_count=sum(p.requires_grad for p in runner.model.parameters()),
            unique_parameter_bytes=sum(p.numel() * p.element_size() for p in runner.model.parameters()))
        if (text.start_layer, text.end_layer, len(text.layers), row['loaded_lora_adapter_ids']) != (0, 60, 60, []):
            raise ValueError('Numeric single actor must hold all60 layers and no loaded adapter')
    if _sequence >= 256 or device != 0 or torch.cuda.device_count() != 1:
        raise ValueError('Bounded one-device numeric capacity scope differs')
    raw = (json.dumps(row, sort_keys=True, allow_nan=False) + '\n').encode()
    fd = os.open(OUT / f'numeric-memory-{os.getpid()}.jsonl', os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'ab') as stream:
        stream.write(raw); stream.flush()
    _sequence += 1
    if row['conservative_free_at_peak_reserved_bytes'] < row['reserve_bytes']:
        raise ValueError('Numeric single-GPU capacity failed2GiB reserve at allocator peak')


def patch_runner(module):
    cls = module.GPUModelRunner
    for name in ('load_model', 'initialize_kv_cache', 'capture_model', 'execute_model'):
        original = getattr(cls, name)
        if getattr(original, '_single5090_numeric', False):
            raise ValueError('Numeric capacity wrapper already installed')
        def make_wrapper(original, phase):
            @wraps(original)
            def wrapped(runner, *args, **kwargs):
                result = original(runner, *args, **kwargs)
                record(runner, phase)
                return result
            wrapped._single5090_numeric = True
            return wrapped
        setattr(cls, name, make_wrapper(original, name))


class Loader(importlib.abc.Loader):
    def __init__(self, original): self.original = original
    def create_module(self, spec): return self.original.create_module(spec)
    def exec_module(self, module):
        self.original.exec_module(module)
        patch_runner(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET: return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        expected = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py'
        if spec is None or Path(spec.origin).resolve() != expected:
            raise ValueError('Numeric capacity requires unchanged installed V2 runner')
        spec.loader = Loader(spec.loader)
        return spec


def install():
    if (os.environ.get('GRPO_SINGLE5090_CAPACITY') != '1' or os.environ.get('CUDA_VISIBLE_DEVICES') != '1'
        or not os.environ.get('INVOCATION_ID') or UNIT not in Path('/proc/self/cgroup').read_text()):
        raise ValueError('Exact opted-in root capacity unit required')
    manifest = json.loads((OUT / 'manifest.json').read_text())
    if manifest['id'] != OUT.name or manifest['unit'] != UNIT or manifest['policy_density_qualified'] is not False:
        raise ValueError('Exact numeric-only manifest required')
    for relative, digest in manifest['source_sha256'].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != digest:
            raise ValueError('Numeric capacity source changed: ' + relative)
    if TARGET in sys.modules: raise ValueError('Numeric observer must precede runner import')
    sys.meta_path.insert(0, Finder())
