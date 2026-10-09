"""Default-off, actual all-rank layer4 v-LoRA operand/reduction trace.

Reuse sealed two-layer loading/owner math; one fresh case1 per implementation.
Diagnostic copies/synchronization exclude these timings from performance graphs.
"""
import argparse
from datetime import timedelta
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROBE = HERE / 'sft31_layer_owner_checkpoint_probe_v1.py'
PLAN = HERE / 'sft31-layer-owner-lora-trace-v1-plan.json'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def require(value, message):
    if not value:
        raise RuntimeError(message)


def retain(arrays, name, value):
    require(name not in arrays, 'Duplicate actual operand: ' + name)
    arrays[name] = value.detach().cpu().contiguous().clone()


def gradient_hook(arrays, name):
    def hook(gradient):
        retain(arrays, name, gradient)  # ReturnNone leaves the original gradient intact.
    return hook


def sealed():
    spec = importlib.util.spec_from_file_location('sealed_two_layer_probe', PROBE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module; spec.loader.exec_module(module)
    return module


def rank_run(mode, output):
    import ctypes
    parent = os.getppid()
    require(parent > 1 and ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) == 0
        and os.getppid() == parent, 'Rank parent-death guard failed')
    rank = int(os.environ['LOCAL_RANK']); config = read(output / 'config.json')
    require(int(os.environ['WORLD_SIZE']) == 6 and os.environ['CUDA_VISIBLE_DEVICES'].split(',') == config['uuids'], 'Six canonical admitted UUIDs required')
    ticks = int(Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')', 1)[1].split()[19])
    write(output / f'rank{rank}.boot.json', {'token': config['token'], 'rank': rank,
        'pid': os.getpid(), 'pgid': os.getpgrp(), 'proc_start_ticks': ticks})
    import torch
    import torch.distributed as dist
    from torch.distributed import init_device_mesh
    from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
    from safetensors.torch import save_file
    torch.set_num_threads(3); torch.set_num_interop_threads(1); torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group('nccl', timeout=timedelta(seconds=60), device_id=torch.device('cuda', rank))
    probe = sealed(); sys.path[:0] = [str(probe.ADAPTERS), str(ROOT / 'benchmarks')]
    native = probe.load_module('qat_actor_native_marlin_linear_v4', probe.NATIVE,
        logical_file=probe.ADAPTERS / 'qat_actor_native_marlin_linear_v4.py')
    native.disable_native_marlin_cpu_mirror(); native.enable_native_marlin_cpu_input_layout_cache()
    events, arrays, phase = [], {}, ['forward']
    policy, owner = probe.build_policy(mode, init_device_mesh('cuda', (6,)), events)
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    rotary = Gemma4TextRotaryEmbedding(policy.config).to(device='cuda')
    setup_peak = torch.cuda.max_memory_allocated()
    require(setup_peak <= 5 * 1024**3, 'Torch setup peak exceeds5GiB')
    target = policy.text_model.layers[0].self_attn.v_proj
    chunks, groups, handles = {'A': [], 'B': []}, [], []
    base_trace = {'stem': 'model.language_model.layers.5.mlp.down_proj', 'active': False, 'captured': False, 'layouts': []}
    def weight_layout(value, origin):
        base_trace['layouts'].append({'origin': origin, 'phase': phase[0], 'shape': list(value.shape),
            'stride': list(value.stride()), 'storage_offset': value.storage_offset(),
            'data_pointer_mod256': value.data_ptr() % 256, 'is_contiguous': value.is_contiguous()})
    old_native_forward, old_native_backward = native.NativeMarlinFixedBase.forward, native.NativeMarlinFixedBase.backward
    def native_forward(ctx, inputs, weight, spec):
        ctx._trace_native_spec = spec
        if spec['stem'] == base_trace['stem']:
            weight_layout(weight, 'control_native_forward_or_replay')
            if 'base.W' not in arrays:
                retain(arrays, 'base.W', weight)
            if base_trace['active'] and phase[0] == 'backward' and 'base.W.replay' not in arrays:
                retain(arrays, 'base.W.replay', weight)
        return old_native_forward(ctx, inputs, weight, spec)
    def trace_backward(original, ctx, gradient):
        first = not base_trace['captured'] and ctx.needs_input_grad[0]
        if first:
            spec = ctx._trace_native_spec if hasattr(ctx, '_trace_native_spec') else ctx.spec
            require(spec['stem'] == base_trace['stem'], 'First actual frozen VJP projection differs')
            base_trace['active'] = True
            retain(arrays, 'base.gO', gradient)
        try:
            result = original(ctx, gradient)  # Saved checkpoint tensor is unpacked only by the original method.
        finally:
            base_trace['active'] = False
        if first:
            require(result[0] is not None and 'base.W' in arrays, 'First actual frozen VJP operand missing')
            retain(arrays, 'base.gI', result[0]); base_trace['captured'] = True
        return result
    native.NativeMarlinFixedBase.forward = staticmethod(native_forward)
    native.NativeMarlinFixedBase.backward = staticmethod(lambda ctx, grad: trace_backward(old_native_backward, ctx, grad))
    managed = sys.modules['sft31_owner_subset_source']._ManagedBase
    old_managed_backward = managed.backward
    if owner:
        old_weight = owner.weight
        def owned_weight(layer, stem):
            value = old_weight(layer, stem)
            if base_trace['active'] and stem == base_trace['stem']:
                weight_layout(value, 'candidate_owner_actual_backward_operand')
                retain(arrays, 'base.W', value)
            return value
        owner.weight = owned_weight
        managed.backward = staticmethod(lambda ctx, grad: trace_backward(old_managed_backward, ctx, grad))
    def pre_target(module, args):
        events.append({'event': 'v_forward', 'phase': phase[0], 'tokens': args[0].shape[-2]})
        if phase[0] == 'forward':
            retain(arrays, 'v.X', args[0]); retain(arrays, 'v.A', module.lora_A.weight); retain(arrays, 'v.B', module.lora_B.weight)
    def post_target(module, args, value):
        if phase[0] == 'forward':
            retain(arrays, 'v.Y', value); value.register_hook(gradient_hook(arrays, 'v.gO'))
    handles += [target.register_forward_pre_hook(pre_target), target.register_forward_hook(post_target)]
    for name, module in [('A', target.lora_A), ('B', target.lora_B)]:
        def chunk_hook(module, args, value, name=name):
            if phase[0] != 'forward':
                return
            index = len(chunks[name]); prefix = f'v.{name}.chunk{index}'
            chunks[name].append({'index': index, 'input_shape': list(args[0].shape), 'output_shape': list(value.shape)})
            retain(arrays, prefix + '.input', args[0]); retain(arrays, prefix + '.output', value)
            value.register_hook(gradient_hook(arrays, prefix + '.gO'))
        handles.append(module.register_forward_hook(chunk_hook))
    original_post = FSDPParamGroup.post_backward
    def audited_post(group, *args, **kwargs):
        ordered = []
        for parameter in group.fsdp_params:
            p = getattr(parameter, '_unsharded_param', None)
            fqn = parameter._param_fqn
            ordered.append({'name': fqn, 'requires_grad': bool(parameter.sharded_param.requires_grad),
                'shape': list(parameter.sharded_param.shape), 'orig_dtype': str(parameter.orig_dtype),
                'reduce_dtype': str(parameter.reduce_dtype)})
            if p is not None and p.grad is not None:
                require('lora_' in fqn, 'Unexpected trainable parameter')
                retain(arrays, 'pre_reduce.' + fqn, p.grad)
        groups.append({'module_fqn': group._module_fqn, 'orig_dtype': str(group._orig_dtype),
            'reduce_dtype': str(group._reduce_dtype), 'ordered_parameters': ordered})
        return original_post(group, *args, **kwargs)
    FSDPParamGroup.post_backward = audited_post
    try:
        tokens = probe.LENGTHS[1][rank]
        generator = torch.Generator(device='cpu').manual_seed(203 + rank)
        inputs = torch.randn((1, tokens, 5376), generator=generator).to(device='cuda', dtype=torch.bfloat16)
        incoming = (torch.randn((1, tokens, 5376), generator=generator) * .01).to(device='cuda', dtype=torch.bfloat16)
        positions = torch.arange(tokens, device='cuda').unsqueeze(0)
        pos = {kind: rotary(inputs, positions, kind) for kind in ('sliding_attention', 'full_attention')}
        masks = {kind: fn(config=policy.config, inputs_embeds=inputs, attention_mask=None,
            past_key_values=None, position_ids=positions) for kind, fn in
            [('sliding_attention', create_sliding_window_causal_mask), ('full_attention', create_causal_mask)]}
        initial = {name: p.to_local().detach().cpu().contiguous().clone() for name, p in policy.named_parameters() if p.requires_grad}
        require(all(t.ne(0).any() for name, t in initial.items() if 'lora_B' in name), 'Nonzero LoRA B required')
        initial_hash = hashlib.sha256(b''.join(n.encode() + t.view(torch.uint8).numpy().tobytes() for n, t in sorted(initial.items()))).hexdigest()
        del initial
        torch.cuda.synchronize(); dist.barrier(); torch.cuda.reset_peak_memory_stats()
        if owner:
            owner.begin_backward_step()
        with torch.autograd.graph.save_on_cpu(pin_memory=False):
            value = policy(inputs, positions, pos, masks)
        phase[0] = 'backward'; value.backward(incoming)
        if owner:
            owner.end_backward_step()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        require(peak <= 5 * 1024**3, 'Torch case peak exceeds5GiB')
        retain(arrays, 'output', value)
        for name, p in policy.named_parameters():
            if p.requires_grad:
                retain(arrays, 'final.' + name, p.grad.to_local())
        require(len(chunks['A']) == len(chunks['B']) == math.ceil(tokens / 1024), 'Original chunk schedule differs')
        require(all(f'v.{name}.chunk{i}.gO' in arrays for name in ('A', 'B') for i in range(len(chunks[name]))), 'Original chunk gradient hook missing')
        require(len([n for n in arrays if n.startswith('pre_reduce.')]) == 6, 'Actual pre-reduction LoRA gradients missing')
        require(base_trace['captured'] and all(name in arrays for name in ('base.W', 'base.gO', 'base.gI')), 'First frozen base VJP not exercised')
        if not owner:
            require('base.W.replay' in arrays and torch.equal(arrays['base.W'].view(torch.uint8),
                arrays['base.W.replay'].view(torch.uint8)), 'Control represented VJP replay weight differs or missing')
        require(all(torch.isfinite(t).all() for t in arrays.values()), 'Nonfinite actual operand')
        if owner:
            require([e['layer'] for e in events if e['event'] == 'owner_acquire'] == [5, 4]
                and owner.current is None and not owner.full and owner.phase == 'idle', 'Owner order/lifetime changed')
        save_file(arrays, str(output / f'rank{rank}.trace.safetensors'))
        write(output / f'rank{rank}.result.json', {'rank': rank, 'mode': mode, 'case': 1,
            'tokens': tokens, 'input_requires_grad': False, 'initial_adapter_sha256': initial_hash,
            'v_lora_scaling': float(target.scaling), 'chunks': chunks, 'events': events,
            'fsdp_post_backward_groups': groups, 'setup_allocator_peak_bytes': setup_peak,
            'first_frozen_base_vjp': base_trace,
            'case_allocator_peak_bytes': peak, 'native_cache': native.cache_readout(),
            'torch': torch.__version__, 'owner_observations': list(owner.observations) if owner else None,
            'array_sha256': sha(output / f'rank{rank}.trace.safetensors'),
            'scope': 'Originalcase1 fixture in fresh two-layer groups, read-only operand/gradient copies; no precedingcase0, no training/performance/quality claim.'})
    finally:
        FSDPParamGroup.post_backward = original_post
        native.NativeMarlinFixedBase.forward = staticmethod(old_native_forward)
        native.NativeMarlinFixedBase.backward = staticmethod(old_native_backward)
        managed.backward = staticmethod(old_managed_backward)
        for handle in handles:
            handle.remove()
        if owner:
            owner.abort()
        dist.destroy_process_group()


def controller(output):
    sys.path.insert(0, str(HERE))
    import pm_sft_controller_v1 as lifetime
    from gpu_queue import sample, LAB
    plan = read(PLAN)
    for path, expected in plan['source_sha256'].items():
        require(sha(Path(path)) == expected, 'Trace source changed: ' + path)
    probe = sealed(); identity = plan['checkpoint_identity']; checkpoint = probe.BASE / 'model.safetensors'; stat = checkpoint.stat()
    require([stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == identity['stat'], 'Checkpoint stat changed')
    with checkpoint.open('rb') as stream:
        n = int.from_bytes(stream.read(8), 'little'); require(0 < n < 16 * 1024**2, 'Header bound')
        require(hashlib.sha256(stream.read(n)).hexdigest() == identity['header_sha256'], 'Checkpoint header changed')
    uuids = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(','); require(uuids == list(lifetime.UUIDS), 'Canonical0–5 UUIDs required')
    descriptors = lifetime.inherited_leases(LAB, uuids); cores = os.sched_getaffinity(0)
    require(0 < len(cores) <= 18, 'Trace must fit18cores')
    before = sample(LAB); require(not before['active_lab_jobs'] and all(all(p['type'] == 'G' for p in g['owners']) for g in before['gpus'].values()), 'Foreign compute/lab owner')
    baseline = {i: before['gpus'][i]['memory_mib'] for i in range(6)}
    output.mkdir(exist_ok=False); write(output / 'plan.json', plan)
    started = time.monotonic(); controller_pid = os.getpid(); process, active, config = None, None, None
    peak_rss, peaks = 0, {i: 0 for i in range(6)}
    def stop(*_):
        raise InterruptedError('Trace interrupted')
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    try:
        for mode in ('control', 'candidate'):
            active = output / mode; active.mkdir(); config = {'token': secrets.token_hex(24), 'uuids': uuids}; write(active / 'config.json', config)
            command = [str(ROOT / 'benchmarks/.venv/bin/python'), '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc-per-node=6', str(Path(__file__).resolve()), '--_rank', mode, '--output', str(active)]
            with (active / 'log.txt').open('x') as log:
                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    pass_fds=tuple(descriptors.values()), start_new_session=True, preexec_fn=lambda: lifetime.child_caps(cores, controller_pid))
                while process.poll() is None:
                    require(time.monotonic() - started < 80, 'Bounded80-second trace deadline')
                    pids = {process.pid}
                    for file in active.glob('rank*.boot.json'):
                        boot = read(file)
                        if boot['token'] == config['token'] and lifetime.descendant(boot['pid'], process.pid):
                            pids.add(boot['pid'])
                    rss = lifetime.process_usage(controller_pid, set(cores))[0] + sum(lifetime.process_usage(pid, set(cores))[0] for pid in pids)
                    peak_rss = max(peak_rss, rss); require(rss <= 48 * 1024**3, 'Trace exceeds48GiB aggregateRSS')
                    current = sample(LAB); require(not current['active_lab_jobs'], 'Lab became active')
                    for i in range(6):
                        gpu = current['gpus'][i]; require(all(p['type'] == 'G' or p['pid'] in pids for p in gpu['owners']), 'Foreign GPU owner')
                        delta = gpu['memory_mib'] - baseline[i]; peaks[i] = max(peaks[i], delta); require(delta <= 8192, 'GPU increment exceeds8GiB')
                    time.sleep(.5)
                require(process.returncode == 0, 'Trace rank group failed: ' + mode)
                lifetime.stop_rank_groups(active, config, process.pid)
        write(output / 'trace-completion.json', {'status': 'ACTUAL_OPERANDS_CAPTURED_NO_NUMERICAL_QUALIFICATION',
            'peak_summed_native_rss_bytes': peak_rss, 'peak_board_increment_mib': peaks,
            'elapsed_seconds_diagnostic_only': time.monotonic() - started, 'diagnostic_timing': True,
            'training_quality': 'UNMEASURED', 'whole_training_dram_gb_s': None})
    finally:
        if process and process.poll() is None:
            lifetime.stop_rank_groups(active, config, process.pid); lifetime.stop(process)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--_rank', choices=('control', 'candidate'))
    parser.add_argument('--output', type=Path); args = parser.parse_args()
    if args._rank:
        rank_run(args._rank, args.output)
    elif args.run:
        controller(args.output)
    else:
        print(json.dumps({'status': 'prepared_only', 'gpu_calls': 0, 'plan': str(PLAN)}))
