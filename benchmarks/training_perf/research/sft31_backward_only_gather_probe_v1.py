"""Research-only six-rank frozen gate projection; no SFT/runtime integration.

Control uses real FSDP with explicit reshard-after-forward. Candidate retains
only a frozen local BF16 shard and gathers it once inside the input VJP.
Synthetic represented BF16 inputs/upstream; original 1024-row matmul schedule.
"""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import sys
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct'
N, K, T, CHUNK, WORLD = 21504, 5376, 1627, 1024, 6
native = None


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha(value):
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(memoryview(value.view(torch.uint8).numpy()).cast('B')).hexdigest()


def native_chunks(inputs, spec):
    return torch.cat([native._native_forward(part, spec)
                      for part in inputs.split(CHUNK, dim=0)], dim=0)


class BackwardOnly(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, shard, spec):
        assert not shard.requires_grad and shard.dtype == torch.bfloat16
        assert tuple(shard.shape) == (N // WORLD, K)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(shard)
        return native_chunks(inputs, spec)

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        (shard,) = ctx.saved_tensors
        assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False
        full = torch.empty((N, K), dtype=shard.dtype, device=shard.device)
        dist.all_gather_into_tensor(full, shard)
        # Each native MLP chunk's BF16 GEMM shape/order is preserved.
        pieces = [part.reshape(-1, N).matmul(full)
                  for part in reversed(grad_output.split(CHUNK, dim=0))]
        gradient = torch.cat(list(reversed(pieces)), dim=0)
        return gradient, None, None


class FrozenProjection(torch.nn.Module):
    def __init__(self, spec, device):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty((N, K), dtype=torch.bfloat16,
                                                     device=device), requires_grad=False)
        self.spec = spec

    def forward(self, inputs):
        return torch.cat([native.NativeMarlinFixedBase.apply(part, self.weight, self.spec)
                          for part in inputs.split(CHUNK, dim=0)], dim=0)


def trace_gathers(path):
    import ijson
    records, kernels = [], []
    with Path(path).open('rb') as stream:
        for event in ijson.items(stream, 'traceEvents.item', use_float=True):
            args = event.get('args', {})
            if event.get('name') == 'record_param_comms' and args.get('Collective name') == '_allgather_base':
                assert args['dtype'] == 'BFloat16' and args['Group size'] == WORLD
                assert args['In msg nelems'] * WORLD == N * K == args['Out msg nelems']
                records.append(event)
            if event.get('cat') == 'kernel' and 'AllGather' in event.get('name', ''):
                kernels.append(event)
    for record in records:
        args = record['args']
        matches = [e for e in kernels if all(e.get('args', {}).get(key) == args.get(key)
                    for key in ('Seq', 'Comms Id', 'Process Group Name'))]
        assert len(matches) == 1, 'Every recorded gather must have one matching actual NCCL kernel'
        record['matched_kernel'] = matches[0]
    return {'count': len(records), 'logical_input_bytes': len(records) * N * K * 2 // WORLD,
            'logical_output_bytes': len(records) * N * K * 2, 'records': records,
            'scope': 'Collective logical buffers; not physical PCIe, DRAM bytes or isolated wall attribution'}


def cpu_check(output):
    """Small mock proves schedule/ownership/no-gradient rules, not CUDA numerics."""
    global N, K, T, CHUNK, native
    from unittest.mock import patch
    N, K, T, CHUNK = 12, 8, 7, 4
    torch.set_num_threads(2)
    full = (torch.arange(N * K).reshape(N, K) / 128).to(torch.bfloat16)
    calls = []

    class Reference(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, spec):
            if ctx.needs_input_grad[0]: ctx.save_for_backward(weight)
            return x.matmul(weight.t())

        @staticmethod
        def backward(ctx, g):
            return g.matmul(ctx.saved_tensors[0]), None, None

    native = SimpleNamespace(_native_forward=lambda x, spec: x.matmul(full.t()),
                             NativeMarlinFixedBase=Reference)
    shard = full[:N // WORLD].clone()
    original = torch.linspace(-1, 1, T * K).reshape(T, K).to(torch.bfloat16)
    upstream = torch.linspace(-.5, .5, T * N).reshape(T, N).to(torch.bfloat16)
    control = FrozenProjection({}, 'cpu'); control.weight.data.copy_(full)

    def gather(out, local):
        assert torch.equal(local, shard)
        calls.append('backward gather'); out.copy_(full)

    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with patch.object(dist, 'all_gather_into_tensor', gather):
        x = original.clone().requires_grad_(True)
        reference = control(x); reference.backward(upstream)
        y = original.clone().requires_grad_(True)
        candidate = BackwardOnly.apply(y, shard, {})
        assert calls == [], 'No candidate forward gather'
        candidate.backward(upstream)
        assert calls == ['backward gather']
        assert torch.equal(reference, candidate) and torch.equal(x.grad, y.grad)
        with torch.no_grad():
            no_grad = BackwardOnly.apply(original, shard, {})
        assert not no_grad.requires_grad and len(calls) == 1
        assert torch.equal(no_grad, reference)
        try:
            BackwardOnly.apply(original, shard[:-1], {})
        except AssertionError:
            pass
        else:
            raise AssertionError('Invalid shard shape accepted')
    report = {'status': 'PASS', 'cuda_initialized': torch.cuda.is_initialized(),
              'checks': ['two identical row-chunk schedules', 'zero forward gather',
                         'one backward gather', 'frozen shard unchanged',
                         'no input gradient: zero gather', 'shape admission',
                         'CPU routing output and gradient byte equality'],
              'scope': 'Mock component semantics only; real six-rank FSDP/NCCL/native CUDA untested',
              'source_sha256': sha(__file__), 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    assert not report['cuda_initialized'] and report['peak_rss_bytes'] <= 1024**3
    with output.open('x') as stream: json.dump(report, stream, indent=2)


def run(args):
    global native
    from torch.distributed import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import distribute_tensor
    plan = json.loads(args.plan.read_text())
    for path, digest in plan['source_sha256'].items(): assert sha(path) == digest, path
    checkpoint = BASE / 'model.safetensors'
    stat = checkpoint.stat()
    assert [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == plan['checkpoint_identity']['stat']
    with checkpoint.open('rb') as stream:
        assert hashlib.sha256(stream.read(struct.unpack('<Q', stream.read(8))[0])).hexdigest() == plan['checkpoint_identity']['header_sha256']
    rank = int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE']) == WORLD and int(os.environ['RANK']) == rank
    torch.cuda.set_device(rank)  # Before allocator cap, FSDP setup or model initialization.
    device = torch.device('cuda', rank)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(1.5 * 1024**3 / torch.cuda.get_device_properties(device).total_memory, rank)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group('nccl', timeout=timedelta(seconds=90), device_id=device)
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationConfig
    from safetensors import safe_open
    from safetensors.torch import save_file
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
    import qat_actor_native_marlin_linear_v4 as native
    native.disable_native_marlin_cpu_mirror()
    stem = 'model.language_model.layers.0.mlp.gate_proj'
    spec = native.make_native_marlin_spec(BASE, stem, (N, K))
    spec.update(group_stems=(stem, stem.replace('gate_proj', 'up_proj')),
                group_shape=(2 * N, K), output_slice=(0, N))
    scheme = QuantizationConfig.model_validate(json.loads((BASE / 'config.json').read_text())['quantization_config']).config_groups['group_0']
    with safe_open(str(checkpoint), framework='pt', device='cpu') as reader:
        packed = {name: reader.get_tensor(stem + '.' + name) for name in ('weight_packed', 'weight_scale', 'weight_shape')}
    dense = PackedQuantizationCompressor.decompress(packed, scheme)['weight'].to(torch.bfloat16)
    del packed
    assert tuple(dense.shape) == (N, K) and not dense.requires_grad
    dense_sha = tensor_sha(dense)
    mesh = init_device_mesh('cuda', (WORLD,))
    control = FrozenProjection(spec, 'meta')
    fully_shard(control, mesh=mesh, reshard_after_forward=True)
    target = control.weight
    control.load_state_dict({'weight': distribute_tensor(dense, target.device_mesh, target.placements)}, assign=True)
    shard = control.weight.to_local().detach().clone()
    check = torch.empty((N, K), dtype=torch.bfloat16, device=device)
    dist.all_gather_into_tensor(check, shard)
    assert torch.equal(check.cpu(), dense), 'Gather must preserve original represented BF16 checkpoint bytes'
    del check, dense
    generator = torch.Generator(device='cpu').manual_seed(17 + rank)
    inputs = (torch.randn((T, K), generator=generator) / 8).to(torch.bfloat16).to(device)
    upstream = (torch.randn((T, N), generator=generator) / 32).to(torch.bfloat16).to(device)
    captured, timings, counter = {}, [], {}
    useful_start = time.monotonic()

    def operation(mode, needs_grad):
        x = inputs.detach().clone().requires_grad_(needs_grad)
        with torch.set_grad_enabled(needs_grad):
            y = control(x) if mode == 'control' else BackwardOnly.apply(x, shard, spec)
            if needs_grad: y.backward(upstream)
        assert torch.isfinite(y).all() and (not needs_grad or torch.isfinite(x.grad).all())
        return y.detach(), x.grad.detach() if needs_grad else None

    # Both implementations warmed before paired ABBA diagnostic timing.
    for mode in ('control', 'candidate'):
        operation(mode, True); torch.cuda.synchronize()
    for mode in ('control', 'candidate', 'candidate', 'control'):
        dist.barrier(); torch.cuda.synchronize(); began = time.perf_counter()
        y, g = operation(mode, True); torch.cuda.synchronize()
        timings.append({'mode': mode, 'seconds': time.perf_counter() - began})
        captured[mode] = {'output': y.cpu(), 'input_gradient': g.cpu()}
    for needs_grad in (True, False):
        for mode in ('control', 'candidate'):
            dist.barrier(); torch.cuda.synchronize()
            key = mode + ('_input_vjp' if needs_grad else '_no_input_grad')
            path = args.output / f'rank{rank}-{key}.trace.json'
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as profile:
                with torch.profiler.record_function(key): operation(mode, needs_grad)
                torch.cuda.synchronize()
            profile.export_chrome_trace(str(path))
            counter[key] = trace_gathers(path)
            expected = (2 if mode == 'control' else 1) if needs_grad else (1 if mode == 'control' else 0)
            assert counter[key]['count'] == expected, (key, counter[key]['count'], expected)
            assert time.monotonic() - useful_start <= 120, 'Bounded component useful-worker budget'
    arrays = {mode + '_' + name: value for mode, item in captured.items() for name, value in item.items()}
    tensor_path = args.output / f'rank{rank}-component.safetensors'
    save_file(arrays, str(tensor_path))
    diagnostics = {}
    for name in ('output', 'input_gradient'):
        a, b = captured['control'][name], captured['candidate'][name]
        delta = b.float() - a.float()
        diagnostics[name] = {'shape': list(a.shape), 'dtype': str(a.dtype),
            'byte_equal': torch.equal(a.view(torch.uint8), b.view(torch.uint8)),
            'control_sha256': tensor_sha(a), 'candidate_sha256': tensor_sha(b),
            'mismatch_elements': int(torch.count_nonzero(delta)),
            'max_abs': float(delta.abs().max()), 'relative_l2': float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(a.float()).clamp_min(1e-30))}
    report = {'scope': 'Synthetic one frozen gate projection; no checkpoint replay, layer batching, SFT quality or cable bandwidth claim',
        'diagnostic_timing': True, 'rank': rank, 'device': torch.cuda.get_device_name(device),
        'torch_version': torch.__version__, 'torch_git': torch.version.git_version,
        'plan_sha256': sha(args.plan), 'source_sha256': plan['source_sha256'],
        'checkpoint_represented_BF16_sha256': dense_sha, 'weight_gather_byte_equal': True,
        'shard_shape': list(shard.shape), 'native_spec': spec,
        'inputs_sha256': tensor_sha(inputs), 'upstream_sha256': tensor_sha(upstream),
        'chunk_rows': [1024, 603], 'paired_ABBA_component_seconds': timings,
        'actual_gathers': counter, 'numerical_diagnostics': diagnostics,
        'native_cache': native.cache_readout(), 'allocator_peak_bytes': torch.cuda.max_memory_allocated(),
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'useful_worker_seconds': time.monotonic() - useful_start,
        'evidence_sha256': {str(p): sha(p) for p in args.output.glob(f'rank{rank}*') if p.is_file()},
        'whole_training_dram_gb_s': None, 'training_quality': 'unmeasured'}
    assert report['allocator_peak_bytes'] <= 1.5 * 1024**3 and report['peak_rss_bytes'] <= 4 * 1024**3
    with (args.output / f'rank{rank}-report.json').open('x') as stream: json.dump(report, stream, indent=2)
    dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cpu-check', action='store_true')
    args = parser.parse_args()
    if args.cpu_check:
        cpu_check(args.output)
    else:
        assert args.plan is not None
        run(args)
