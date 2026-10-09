"""Default-off actual factory MLP call-path gate, not a training benchmark."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time
from types import MethodType, ModuleType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ADAPTERS = ROOT / 'grpo_workstation_lab/adapters'
BASE = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct'
DRAFT = HERE / 'sft31-gate-up-output-reuse-v1.draft.py'
PLAN = HERE / 'sft31-gate-up-operation-v1-plan.json'
UUID = 'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def load_native(name):
    module = ModuleType(name)
    # The native module computes its repo/checkpoint root from __file__.
    module.__file__ = str(ADAPTERS / 'qat_actor_native_marlin_linear_v4.py')
    sys.modules[name] = module
    exec(compile(DRAFT.read_text(), str(DRAFT), 'exec'), module.__dict__)
    module.disable_native_marlin_cpu_mirror()
    module.enable_native_marlin_cpu_input_layout_cache()
    return module


def bind(mlp, native):
    for name in ('gate_proj', 'up_proj', 'down_proj'):
        projection = getattr(mlp, name)
        projection.forward = MethodType(native._native_linear_forward, projection)


def compare(a, b):
    import torch
    assert a.shape == b.shape and a.dtype == b.dtype
    exact = torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    error2 = reference2 = candidate2 = dot = maximum = 0.
    unequal = 0
    for aa, bb in zip(a.reshape(-1).split(262144), b.reshape(-1).split(262144)):
        assert torch.isfinite(aa).all() and torch.isfinite(bb).all()
        x, y = aa.double(), bb.double()
        delta = x-y
        error2 += delta.square().sum().item()
        reference2 += y.square().sum().item()
        candidate2 += x.square().sum().item()
        dot += x.dot(y).item()
        maximum = max(maximum, delta.abs().max().item())
        unequal += x.ne(y).sum().item()
    assert reference2 > 0 and candidate2 > 0
    return {'raw_bytes_exact': exact, 'unequal_elements': unequal, 'max_abs': maximum,
            'error_rms': (error2/a.numel())**.5, 'reference_rms': (reference2/a.numel())**.5,
            'relative_l2': (error2/reference2)**.5, 'cosine': dot/(reference2*candidate2)**.5}


def topology():
    import torch
    import qat_bf16_recomputed_policy_v25 as factory
    from qat_recomputed_mlp_policy_v1 import RecomputedMLP
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP
    full = factory.make_policy(BASE)
    mlp = full.text_model.layers[4].mlp
    assert type(mlp) is RecomputedMLP and mlp._original_forward is Gemma4TextMLP.forward
    assert all(type(getattr(mlp, n)) is torch.nn.Linear for n in ('gate_proj', 'up_proj', 'down_proj'))
    assert mlp.gate_proj._actor_native_marlin_spec['group_shape'] == (43008, 5376)
    del full
    return mlp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'scope': __doc__, 'plan': str(PLAN)}))
        return
    plan = json.loads(PLAN.read_text())
    for path, expected in plan['source_sha256'].items():
        assert sha(path) == expected, path
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == UUID
    import psutil
    import pynvml as nvml
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationConfig
    sys.path.insert(0, str(ADAPTERS))
    sys.path.insert(0, str(ROOT / 'benchmarks'))
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(2.5*1024**3/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    began, stop, peaks = time.monotonic(), threading.Event(), {'host': 0, 'GPU': 0}
    nvml.nvmlInit()
    handle = nvml.nvmlDeviceGetHandleByUUID(UUID)
    process = psutil.Process()
    def guard():
        while not stop.wait(.05):
            peaks['host'] = max(peaks['host'], process.memory_info().rss)
            peaks['GPU'] = max(peaks['GPU'], nvml.nvmlDeviceGetMemoryInfo(handle).used)
            if peaks['host'] > 8*1024**3 or peaks['GPU'] > 4*1024**3 or time.monotonic()-began > 75:
                os._exit(87)
    threading.Thread(target=guard, daemon=True).start()
    control, candidate = load_native('gate_up_control'), load_native('gate_up_candidate')
    candidate.enable_native_marlin_gate_up_output_reuse()
    mlp = topology()
    pairs = {'control': copy.deepcopy(mlp), 'candidate': copy.deepcopy(mlp)}
    scheme = QuantizationConfig.model_validate(json.loads((BASE/'config.json').read_text())['quantization_config']).config_groups['group_0']
    with safe_open(BASE/'model.safetensors', framework='pt', device='cpu') as checkpoint:
        for name in ('gate_proj', 'up_proj', 'down_proj'):
            stem = f'model.language_model.layers.4.mlp.{name}'
            state = {key: checkpoint.get_tensor(stem+'.'+key) for key in ('weight_packed', 'weight_scale', 'weight_shape')}
            dense = PackedQuantizationCompressor.decompress(state, scheme)['weight'].to(device='cuda', dtype=torch.bfloat16)
            for pair in pairs.values():
                getattr(pair, name).weight = torch.nn.Parameter(dense, requires_grad=False)
            del state, dense
    bind(pairs['control'], control)
    bind(pairs['candidate'], candidate)
    del mlp
    trace, tracing = [], [True]
    for name, native in (('control', control), ('candidate', candidate)):
        original = native._native_forward
        def observed(inputs, spec, name=name, native=native, original=original):
            if not tracing[0]:
                return original(inputs, spec)
            before = native.cache_readout()
            identity = {'implementation': name, 'stem': spec['stem'], 'input_python_id': id(inputs),
                        'shape': list(inputs.shape), 'stride': list(inputs.stride()), 'version': inputs._version,
                        'storage_identity': inputs.untyped_storage()._cdata, 'offset': inputs.storage_offset()}
            output = original(inputs, spec)
            if tracing[0]:
                after = native.cache_readout()
                trace.append({**identity, 'kernel_calls_delta': after['native_forward_calls']-before['native_forward_calls'],
                              'reuse_hits_delta': after['GPU_gate_up_output_hits']-before['GPU_gate_up_output_hits']})
            return output
        native._native_forward = observed
    generator = torch.Generator(device='cpu').manual_seed(1703)
    x = (torch.randn((1, 1627, 5376), generator=generator)*.25).to(device='cuda', dtype=torch.bfloat16)
    upstream = (torch.randn(x.shape, generator=generator)*.01).to(device='cuda', dtype=torch.bfloat16)
    def operation(name):
        leaf = x.detach().clone().requires_grad_(True)
        output = pairs[name](leaf)
        output.backward(upstream)
        return output.detach(), leaf.grad.detach()
    arrays = {}
    for name in pairs:
        output, gradient = operation(name)
        torch.cuda.synchronize()
        arrays[name] = {'output': output.cpu().contiguous(), 'input_vjp': gradient.cpu().contiguous()}
        save_file(arrays[name], str(args.output/(name+'.safetensors')))
        del output, gradient
    numeric = {key: compare(arrays['candidate'][key], arrays['control'][key]) for key in arrays['control']}
    forward_trace = trace.copy()
    before_fallback = candidate.cache_readout()
    fallback = []
    with torch.no_grad():
        part = x[:, :603].clone()
        pairs['candidate'].gate_proj(part)
        part.add_(1/128)
        a, b = pairs['candidate'].up_proj(part), pairs['control'].up_proj(part)
        fallback.append({'name': 'inplace_mutation', 'exact': torch.equal(a.view(torch.uint8), b.view(torch.uint8))})
        pairs['candidate'].gate_proj(part)
        other = part.view_as(part)
        a, b = pairs['candidate'].up_proj(other), pairs['control'].up_proj(other)
        fallback.append({'name': 'different_view_identity_same_values', 'exact': torch.equal(a.view(torch.uint8), b.view(torch.uint8))})
        pairs['candidate'].gate_proj(part)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            a, b = pairs['candidate'].up_proj(part), pairs['control'].up_proj(part)
        stream.synchronize()
        fallback.append({'name': 'different_stream_with_explicit_ordering', 'exact': torch.equal(a.view(torch.uint8), b.view(torch.uint8))})
        del a, b, part, other
    after_fallback = candidate.cache_readout()
    assert after_fallback['GPU_gate_up_output_hits'] == before_fallback['GPU_gate_up_output_hits']
    assert all(row['exact'] for row in fallback)
    tracing[0] = False
    useful_hits = sum(row['reuse_hits_delta'] for row in forward_trace if row['implementation'] == 'candidate')
    timings = []
    if useful_hits and all(row['raw_bytes_exact'] for row in numeric.values()):
        for _ in range(2):
            for name in pairs:
                out, grad = operation(name)
                del out, grad
        for repetition in range(3):
            for name in ('control', 'candidate', 'candidate', 'control'):
                torch.cuda.synchronize()
                start = time.perf_counter()
                out, grad = operation(name)
                torch.cuda.synchronize()
                timings.append({'repetition': repetition, 'implementation': name, 'complete_seconds': time.perf_counter()-start})
                del out, grad
    torch.cuda.synchronize()
    stop.set()
    nvml.nvmlShutdown()
    report = {'status': 'component_screen_complete', 'scope': plan['scope'], 'numeric': numeric,
              'actual_entry_trace': trace, 'paired_entry_trace': forward_trace, 'actual_reuse_hits': useful_hits,
              'fallback': fallback, 'timings': timings,
              'median_complete_seconds': {name: statistics.median(r['complete_seconds'] for r in timings if r['implementation']==name) for name in pairs} if timings else None,
              'cache': {name: native.cache_readout() for name, native in (('control', control), ('candidate', candidate))},
              'decision': 'cheap rejection: no actual-entry hits' if not useful_hits else 'operation evidence only; no fulltraining integration or quality promotion',
              'peak_host_RSS_bytes': peaks['host'], 'peak_NVML_total_bytes': peaks['GPU'],
              'peak_Torch_allocated_bytes': torch.cuda.max_memory_allocated(), 'wall_seconds': time.monotonic()-began,
              'whole_training_speedup': None, 'training_quality': 'unmeasured', 'source_sha256': plan['source_sha256'],
              'retained_arrays_sha256': {str(args.output/(n+'.safetensors')): sha(args.output/(n+'.safetensors')) for n in pairs}}
    with (args.output/'gate-up-operation.json').open('x') as stream:
        json.dump(report, stream, indent=2); stream.write('\n')
    print(json.dumps({key: report[key] for key in ('actual_reuse_hits', 'numeric', 'median_complete_seconds', 'wall_seconds')}))


if __name__ == '__main__':
    main()
