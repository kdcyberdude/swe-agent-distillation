"""Default-off read-only backward-boundary trace of the sealed two-layer case1.

All original projection/norm backward methods execute exactly once. Node hooks
observe residual/gating gradients before accumulation and return None. These
synchronized copies are diagnostics, never throughput or quality evidence.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = HERE / 'sft31_layer_owner_lora_trace_v1.py'
PLAN = HERE / 'sft31-layer-owner-backward-trace-v1-plan.json'


def load_previous():
    spec = importlib.util.spec_from_file_location('sealed_lora_trace_v1', PREVIOUS)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module; spec.loader.exec_module(module)
    return module


def require(value, message):
    if not value:
        raise RuntimeError(message)


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def layout(value):
    return {'shape': list(value.shape), 'stride': list(value.stride()),
        'storage_offset': value.storage_offset(), 'data_pointer_mod256': value.data_ptr() % 256,
        'is_contiguous': value.is_contiguous(), 'dtype': str(value.dtype)}


class Boundaries:
    def __init__(self, torch, arrays=None):
        self.torch, self.arrays = torch, {} if arrays is None else arrays
        self.backward, self.stack, self.counts = False, [], {}
        self.records, self.order, self.weights, self.handles, self.restore = [], [], {}, [], []

    def retain(self, name, value):
        require(name not in self.arrays, 'Duplicate boundary: ' + name)
        self.arrays[name] = value.detach().cpu().contiguous().clone()

    def digest(self, value):
        cpu = value.detach().cpu().contiguous()
        return hashlib.sha256(memoryview(cpu.view(self.torch.uint8).numpy())).hexdigest()

    def key(self, prefix):
        index = self.counts.get(prefix, 0); self.counts[prefix] = index + 1
        return f'{prefix}.call{index}'

    def hook(self, name):
        def observe(gradient):
            self.backward = True
            self.order.append({'event': 'tensor_gradient', 'name': name})
            self.retain(name, gradient)
        return observe

    def mark_backward(self, gradient):
        self.backward = True

    def module(self, module, name, scoped=False):
        pending = []
        def before(module, args, kwargs):
            if scoped:
                self.stack.append(name)
            key = None if self.backward else self.key('module.' + name)
            pending.append(key)
            if self.backward:
                return
            value = args[0] if args else kwargs.get('hidden_states', kwargs.get('inputs'))
            require(isinstance(value, self.torch.Tensor), 'Expected actual tensor input: ' + name)
            self.records.append({'kind': 'module', 'key': key, 'name': name,
                'input_layout': layout(value), 'input_sha256': self.digest(value)})
            if value.requires_grad:
                # This observes the accumulated gradient of the original tensor.
                value.register_hook(self.hook(key + '.gX_accumulated'))
        def after(module, args, kwargs, value):
            key = pending.pop()
            if scoped:
                require(self.stack and self.stack.pop() == name, 'Scope ordering changed')
            if key is None or value is None:
                return
            tensor = value[0] if isinstance(value, tuple) else value
            require(isinstance(tensor, self.torch.Tensor), 'Expected actual tensor output: ' + name)
            next(r for r in reversed(self.records) if r['key'] == key)['output_sha256'] = self.digest(tensor)
            if tensor.requires_grad:
                tensor.register_hook(self.hook(key + '.gY'))
        self.handles += [module.register_forward_pre_hook(before, with_kwargs=True),
            module.register_forward_hook(after, with_kwargs=True, always_call=True)]

    def mode(self):
        from torch.overrides import TorchFunctionMode
        boundaries = self
        class ObserveArithmetic(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                value = func(*args, **(kwargs or {}))
                name = getattr(func, '__name__', '')
                scope = boundaries.stack[-1] if boundaries.stack else ''
                if boundaries.backward or name not in ('add', '__add__', 'mul', '__mul__') \
                        or not (scope in ('layer4', 'layer5', 'layer4.mlp', 'layer5.mlp')) \
                        or not isinstance(value, boundaries.torch.Tensor) or not value.requires_grad:
                    return value
                node = value.grad_fn
                require(node is not None, 'Actual arithmetic node missing')
                operands = [v for v in args[:2] if isinstance(v, boundaries.torch.Tensor)]
                if len(operands) != 2:
                    return value
                key = boundaries.key(f'arithmetic.{scope}.{name.strip("_")}')
                if 'mul' in name:
                    for i, operand in enumerate(operands):
                        boundaries.retain(key + f'.X{i}', operand)
                    boundaries.retain(key + '.Y', value)
                boundaries.records.append({'kind': 'arithmetic', 'key': key, 'scope': scope,
                    'operator': name, 'node': type(node).__name__,
                    'operand_layouts': [layout(v) for v in operands], 'output_layout': layout(value),
                    'operand_sha256': [boundaries.digest(v) for v in operands],
                    'output_sha256': boundaries.digest(value)})
                def observe(grad_inputs, grad_outputs):
                    boundaries.backward = True
                    boundaries.order.append({'event': 'arithmetic_backward', 'key': key})
                    for side, gradients in [('gI', grad_inputs), ('gO', grad_outputs)]:
                        for i, gradient in enumerate(gradients):
                            if gradient is not None:
                                boundaries.retain(key + f'.{side}{i}', gradient)
                boundaries.handles.append(node.register_hook(observe))
                return value
        return ObserveArithmetic()

    def primitive(self, cls, kind, stem_getter):
        original_forward, original_backward = cls.forward, cls.backward
        def forward(ctx, inputs, weight, *rest):
            stem = stem_getter(rest)
            key = self.key(f'{kind}.{stem}') if not self.backward else None
            if key is not None:
                ctx._boundary_key = key
                record = {'kind': kind, 'key': key, 'stem': stem, 'input_layout': layout(inputs),
                    'weight_layout': layout(weight) if weight is not None else None}
                if kind == 'norm':
                    self.retain(key + '.X', inputs)
                else:
                    record['input_sha256'] = self.digest(inputs)
                self.records.append(record)
                if kind == 'native' and stem not in self.weights and not hasattr(weight, 'to_local'):
                    self.weights[stem] = {'sha256': self.digest(weight), 'layout': layout(weight),
                        'origin': 'actual_control_forward_dense_weight'}
                if kind == 'norm' and weight is not None:
                    self.retain(key + '.W', weight)
            elif kind == 'native':
                self.order.append({'event': 'native_checkpoint_replay', 'stem': stem,
                    'input_layout': layout(inputs), 'input_sha256': self.digest(inputs)})
                if not hasattr(weight, 'to_local') and 'replay_sha256' not in self.weights[stem]:
                    replay = self.digest(weight)
                    require(replay == self.weights[stem]['sha256'], 'Actual control replay weight differs')
                    self.weights[stem].update(replay_sha256=replay, replay_layout=layout(weight))
            value = original_forward(ctx, inputs, weight, *rest)
            if key is not None:
                if kind == 'norm':
                    self.retain(key + '.Y', value)
                else:
                    record['output_sha256'] = self.digest(value)
            return value
        def backward(ctx, gradient):
            self.backward = True
            key = getattr(ctx, '_boundary_key', None)
            require(key is not None, 'Original primitive context lacks initial-forward boundary')
            self.order.append({'event': 'primitive_backward_enter', 'kind': kind, 'key': key})
            self.retain(key + '.gO', gradient)
            result = original_backward(ctx, gradient)  # Original alone performs the saved-tensor unpack.
            if result[0] is not None:
                self.retain(key + '.gI', result[0])
            self.order.append({'event': 'primitive_backward_exit', 'kind': kind, 'key': key})
            return result
        cls.forward, cls.backward = staticmethod(forward), staticmethod(backward)
        self.restore.append(lambda: (setattr(cls, 'forward', staticmethod(original_forward)),
            setattr(cls, 'backward', staticmethod(original_backward))))

    def install(self, policy, owner, native):
        self.primitive(native.NativeMarlinFixedBase, 'native', lambda rest: rest[0]['stem'])
        managed = sys.modules['sft31_owner_subset_source']._ManagedBase
        if owner:
            self.primitive(managed, 'native', lambda rest: rest[0]['stem'])
            original_acquire = owner.acquire
            def acquire(layer):
                original_acquire(layer)
                for stem, weight in owner.full.items():
                    require(stem not in self.weights, 'Repeated owner acquisition')
                    self.weights[stem] = {'sha256': self.digest(weight), 'layout': layout(weight),
                        'origin': 'actual_candidate_backward_owned_dense_weight'}
            owner.acquire = acquire
        import qat_actor_eager_native_norm_forward_v2 as norm
        self.primitive(norm.EagerNormReleasedCacheVJP, 'norm', lambda rest: rest[0])
        def mark(module, args, value):
            value.register_hook(self.mark_backward)
        self.handles.append(policy.register_forward_hook(mark))
        for index, layer in enumerate(policy.text_model.layers):
            name = f'layer{index + 4}'
            self.module(layer, name, scoped=True)
            self.module(layer.mlp, name + '.mlp', scoped=True)
            self.module(layer.self_attn, name + '.attention', scoped=True)
            for suffix in ('input_layernorm', 'post_attention_layernorm',
                           'pre_feedforward_layernorm', 'post_feedforward_layernorm'):
                self.module(getattr(layer, suffix), name + '.' + suffix)
            for suffix in ('q_norm', 'k_norm', 'v_norm'):
                self.module(getattr(layer.self_attn, suffix), name + '.attention.' + suffix)

    def close(self):
        for handle in self.handles:
            handle.remove()
        for restore in reversed(self.restore):
            restore()


def rank_run(mode, output):
    previous = load_previous(); original_sealed = previous.sealed
    state = {}
    def sealed():
        probe = original_sealed(); original_build = probe.build_policy
        def build(mode, mesh, events):
            policy, owner = original_build(mode, mesh, events)
            import torch
            boundaries = Boundaries(torch); boundaries.install(policy, owner,
                sys.modules['qat_actor_native_marlin_linear_v4'])
            state.update(boundaries=boundaries, mode=boundaries.mode())
            state['mode'].__enter__()
            return policy, owner
        probe.build_policy = build
        return probe
    previous.sealed = sealed
    try:
        previous.rank_run(mode, output)
        import torch
        from safetensors.torch import save_file
        boundaries = state['boundaries']; rank = int(os.environ['LOCAL_RANK'])
        require(not boundaries.stack, 'Unclosed actual forward scope')
        require(len(boundaries.weights) == 13, 'All actual sliding/full represented weights required')
        require(all(torch.isfinite(v).all() for v in boundaries.arrays.values()), 'Nonfinite boundary')
        require(len([r for r in boundaries.records if r['kind'] == 'arithmetic'
            and r['scope'] in ('layer4', 'layer5') and r['node'].startswith('AddBackward')]) == 4,
            'Actual two residual adds per decoder were not captured')
        path = output / f'rank{rank}.backward.safetensors'; save_file(boundaries.arrays, str(path))
        write(output / f'rank{rank}.backward.json', {'schema': 'sft31_readonly_backward_boundaries_v1',
            'rank': rank, 'mode': mode, 'records': boundaries.records, 'actual_backward_order': boundaries.order,
            'represented_weight_sha256': boundaries.weights, 'array_sha256': previous.sha(path),
            'array_bytes': sum(v.numel() * v.element_size() for v in boundaries.arrays.values()),
            'diagnostic_timing': True, 'original_numerical_gate': False,
            'training_quality': 'UNMEASURED', 'whole_training_dram_gb_s': None,
            'limits': 'Input Tensor hooks observe accumulated gradients; arithmetic node hooks observe branch gradients before accumulation. Original primitive backward alone unpacks saved tensors exactly once. Replay record hashes/layouts do not establish replay scheduling repeatability.'})
    finally:
        if state:
            state['mode'].__exit__(None, None, None); state['boundaries'].close()


def controller(output):
    previous = load_previous(); sys.path.insert(0, str(HERE))
    import pm_sft_controller_v1 as lifetime
    from gpu_queue import sample, LAB
    plan = previous.read(PLAN)
    for path, expected in plan['source_sha256'].items():
        require(previous.sha(Path(path)) == expected, 'Source changed: ' + path)
    probe = previous.sealed(); checkpoint = probe.BASE / 'model.safetensors'; stat = checkpoint.stat()
    require([stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == plan['checkpoint_identity']['stat'], 'Checkpoint changed')
    with checkpoint.open('rb') as stream:
        n = int.from_bytes(stream.read(8), 'little'); require(0 < n < 16 * 1024**2, 'Header bound')
        require(hashlib.sha256(stream.read(n)).hexdigest() == plan['checkpoint_identity']['header_sha256'], 'Header changed')
    uuids = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(','); require(uuids == list(lifetime.UUIDS), 'Canonical0–5 UUIDs required')
    descriptors = lifetime.inherited_leases(LAB, uuids); cores = os.sched_getaffinity(0)
    require(0 < len(cores) <= 18, 'Requires at most18cores')
    before = sample(LAB); require(not before['active_lab_jobs'] and all(all(p['type'] == 'G'
        for p in g['owners']) for g in before['gpus'].values()), 'Foreign compute/lab owner')
    baseline = {i: before['gpus'][i]['memory_mib'] for i in range(6)}
    output.mkdir(exist_ok=False); write(output / 'plan.json', plan)
    started = time.monotonic(); controller_pid = os.getpid(); process, active, config = None, None, None
    peak_rss, peaks = 0, {i: 0 for i in range(6)}
    def stop(*_):
        raise InterruptedError('Trace interrupted')
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    try:
        for mode in ('control', 'candidate'):
            active = output / mode; active.mkdir(); config = {'token': secrets.token_hex(24), 'uuids': uuids}
            write(active / 'config.json', config)
            command = [str(ROOT / 'benchmarks/.venv/bin/python'), '-m', 'torch.distributed.run',
                '--standalone', '--nnodes=1', '--nproc-per-node=6', str(Path(__file__).resolve()),
                '--_rank', mode, '--output', str(active)]
            with (active / 'log.txt').open('x') as log:
                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    pass_fds=tuple(descriptors.values()), start_new_session=True,
                    preexec_fn=lambda: lifetime.child_caps(cores, controller_pid))
                while process.poll() is None:
                    require(time.monotonic() - started < 80, 'Bounded80-second trace deadline')
                    pids = {process.pid}
                    for file in active.glob('rank*.boot.json'):
                        boot = previous.read(file)
                        if boot['token'] == config['token'] and lifetime.descendant(boot['pid'], process.pid):
                            pids.add(boot['pid'])
                    rss = lifetime.process_usage(controller_pid, set(cores))[0] + sum(lifetime.process_usage(pid, set(cores))[0] for pid in pids)
                    peak_rss = max(peak_rss, rss); require(rss <= 48 * 1024**3, '48GiB aggregateRSS cap')
                    current = sample(LAB); require(not current['active_lab_jobs'], 'Lab became active')
                    for i in range(6):
                        gpu = current['gpus'][i]; require(all(p['type'] == 'G' or p['pid'] in pids for p in gpu['owners']), 'Foreign GPU owner')
                        delta = gpu['memory_mib'] - baseline[i]; peaks[i] = max(peaks[i], delta)
                        require(delta <= 8192, '8GiB GPU increment cap')
                    time.sleep(.5)
                require(process.returncode == 0, 'Rank group failed: ' + mode)
                lifetime.stop_rank_groups(active, config, process.pid)
        write(output / 'trace-completion.json', {'status': 'ACTUAL_BOUNDARIES_CAPTURED_NO_NUMERICAL_QUALIFICATION',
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
