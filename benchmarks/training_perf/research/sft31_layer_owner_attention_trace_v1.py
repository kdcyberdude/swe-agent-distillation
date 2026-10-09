"""Default-off real layer5 attention/RoPE capture on original ranks2 and3.

Reuse sealed two-layer case1 and arithmetic. No saved-tensor peeking; original
attention backward runs once. Profiling/copies make this diagnostic timing.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import FunctionType, MethodType

HERE = Path(__file__).resolve().parent
PLAN = HERE / 'sft31-layer-owner-attention-trace-v1-plan.json'
PREVIOUS = HERE / 'sft31_layer_owner_lora_trace_v1.py'
CONTROLLER = HERE / 'sft31_layer_owner_backward_trace_v1.py'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module; spec.loader.exec_module(module)
    return module


def require(value, message):
    if not value:
        raise RuntimeError(message)


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def copy_function(function, replacements):
    copied = FunctionType(function.__code__, {**function.__globals__, **replacements},
        function.__name__, function.__defaults__, function.__closure__)
    copied.__kwdefaults__ = function.__kwdefaults__
    return copied


class AttentionCapture:
    def __init__(self, torch, output, rank):
        self.torch, self.output, self.rank = torch, output, rank
        self.arrays, self.layouts, self.records, self.handles = {}, {}, [], []
        self.backward, self.counts, self.restore = False, {}, []
        self.configuration, self.kernel_events = {}, []

    def retain(self, name, value):
        require(name not in self.arrays, 'Duplicate actual attention operand: ' + name)
        self.layouts[name] = {'shape': list(value.shape), 'stride': list(value.stride()),
            'storage_offset': value.storage_offset(), 'data_pointer_mod256': value.data_ptr() % 256,
            'is_contiguous': value.is_contiguous(), 'dtype': str(value.dtype), 'device': str(value.device)}
        self.arrays[name] = value.detach().cpu().contiguous().clone()

    def gradient(self, name):
        def observe(value):
            self.backward = True; self.retain(name, value)
        return observe

    def mark(self, value):
        self.backward = True

    def install(self, policy):
        torch = self.torch
        import gemma_tiled_efficient_training_v8 as attention
        import gemma_tiled_efficient_training_v4 as kernel
        import qat_chunked_activations_policy_v1 as activations
        layer = policy.text_model.layers[1]; module = layer.self_attn
        require(module.layer_idx == 5 and module.layer_type == 'full_attention'
            and module.v_proj is None and module.num_key_value_groups == 8,
            'Exact layer5 full32Q/4KV K=V topology required')
        require(policy.config._attn_implementation == attention.NAME, 'Actual attention8 backend required')
        self.configuration = {'actual_backend': policy.config._attn_implementation, 'layer_idx': 5,
            'query_chunk': attention.QUERY_CHUNK, 'backward_query_head_chunk': attention.BACKWARD_QUERY_HEAD_CHUNK,
            'forward_query_head_chunk': kernel.QUERY_HEAD_CHUNK, 'groups': module.num_key_value_groups,
            'window': module.sliding_window, 'scaling': module.scaling,
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'deterministic_warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
            'allow_bf16_reduced_precision_reduction': torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            'allow_tf32': torch.backends.cuda.matmul.allow_tf32, 'torch': torch.__version__,
            'torch_cuda': torch.version.cuda, 'torch_git_version': torch.version.git_version,
            'num_splits_key': None,
            'num_splits_key_limit': 'Public profiler exposes actual kernel names/grids, not the internal C++ split count. No inferred value.'}
        def mark(module, args, value):
            value.register_hook(self.mark)
        self.handles.append(policy.register_forward_hook(mark))
        def norm(module, args, value):
            if not self.backward:
                self.retain('query_norm.X', args[0]); self.retain('query_norm.Y', value)
                self.retain('query_norm.W', module.weight)
                value.register_hook(self.gradient('query_norm.gY'))
        self.handles.append(module.q_norm.register_forward_hook(norm))
        original_forward = module.forward.__func__
        require(original_forward.__globals__['apply_rotary_pos_emb'] is activations.chunked_rotary,
            'Original installed attention copied rotary binding differs')
        original_piece = activations.chunked_rotary.__globals__['apply_rotary_pos_emb']
        def piece(inputs, cos, sin, unsqueeze_dim=1):
            if self.backward:
                return original_piece(inputs, cos, sin, unsqueeze_dim=unsqueeze_dim)
            kind = 'Q' if inputs.shape[-2] == 32 else 'K'
            require(inputs.shape[-2] in (32, 4) and unsqueeze_dim == 2, 'Original fullRoPE geometry differs')
            index = self.counts.get(kind, 0); self.counts[kind] = index + 1
            prefix = f'rope.{kind}.piece{index}'
            self.retain(prefix + '.X', inputs); self.retain(prefix + '.cos', cos); self.retain(prefix + '.sin', sin)
            if inputs.requires_grad:
                inputs.register_hook(self.gradient(prefix + '.gI'))
            value = original_piece(inputs, cos, sin, unsqueeze_dim=unsqueeze_dim)
            self.retain(prefix + '.Y', value)
            if value.requires_grad:
                value.register_hook(self.gradient(prefix + '.gO'))
            return value
        copied_rotary = copy_function(activations.chunked_rotary, {'apply_rotary_pos_emb': piece})
        module.forward = MethodType(copy_function(original_forward, {'apply_rotary_pos_emb': copied_rotary}), module)
        self.restore.append(lambda: setattr(module, 'forward', MethodType(original_forward, module)))
        cls = attention._ReleasedInputsBackward
        original_attention_forward, original_attention_backward = cls.forward, cls.backward
        def forward(ctx, q, k, v, module, *rest):
            ctx._actual_attention_capture = module.layer_idx == 5
            initial = ctx._actual_attention_capture and not self.backward
            if initial:
                for name, value in [('Q', q), ('K', k), ('V', v)]:
                    self.retain('attention.' + name, value)
                mask, dropout, scaling, is_causal, position_bias, kwargs = rest
                self.records.append({'kind': 'original_attention_forward', 'mask_length': mask.length,
                    'mask_window': mask.window, 'dropout': dropout, 'scaling': scaling,
                    'is_causal': is_causal, 'position_bias': position_bias,
                    'keyword_names': sorted(kwargs)})
            value = original_attention_forward(ctx, q, k, v, module, *rest)
            if initial:
                self.retain('attention.Y', value)
            return value
        def backward(ctx, incoming):
            if not ctx._actual_attention_capture:
                return original_attention_backward(ctx, incoming)
            self.backward = True; self.retain('attention.gO', incoming)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA], record_shapes=True,
                    profile_memory=False, with_stack=False) as profile:
                result = original_attention_backward(ctx, incoming)  # Only original reads ctx.saved_tensors.
            for name, value in zip(('gQ', 'gK', 'gV'), result[:3]):
                self.retain('attention.' + name, value)
            path = self.output / f'rank{self.rank}.attention-chrome.json'
            profile.export_chrome_trace(str(path))
            for event in profile.events():
                if 'attention' in event.name or 'scaled_dot_product' in event.name or 'fmha' in event.name \
                        or str(event.device_type) == 'DeviceType.CUDA':
                    self.kernel_events.append({'name': event.name, 'device_type': str(event.device_type),
                        'input_shapes': event.input_shapes, 'device_index': event.device_index,
                        'kernels': [{'name': k.name, 'device': k.device} for k in event.kernels]})
            self.records.append({'kind': 'original_attention_backward_once', 'profile_sha256': sha(path)})
            return result
        cls.forward, cls.backward = staticmethod(forward), staticmethod(backward)
        self.restore.append(lambda: (setattr(cls, 'forward', staticmethod(original_attention_forward)),
            setattr(cls, 'backward', staticmethod(original_attention_backward))))

    def close(self):
        for handle in self.handles:
            handle.remove()
        for restore in reversed(self.restore):
            restore()


def rank_run(mode, output):
    previous = load('sealed_lora_trace_attention_parent', PREVIOUS)
    original_sealed, state = previous.sealed, {}
    def sealed():
        probe = original_sealed(); original_build = probe.build_policy
        def build(mode, mesh, events):
            policy, owner = original_build(mode, mesh, events)
            rank = int(os.environ['LOCAL_RANK'])
            if rank in (2, 3):
                import torch
                capture = AttentionCapture(torch, output, rank); capture.install(policy)
                state['capture'] = capture
            return policy, owner
        probe.build_policy = build
        return probe
    previous.sealed = sealed
    try:
        previous.rank_run(mode, output)
        rank = int(os.environ['LOCAL_RANK'])
        if state:
            import torch
            from safetensors.torch import save_file
            capture = state['capture']; arrays = capture.arrays
            require(all(torch.isfinite(t).all() for t in arrays.values()), 'Nonfinite attention operand')
            require(all(name in arrays for name in ('attention.Q', 'attention.K', 'attention.V',
                'attention.gO', 'attention.gQ', 'attention.gK', 'attention.gV', 'query_norm.gY')), 'Actual attention boundary missing')
            require(len([r for r in capture.records if r['kind'] == 'original_attention_backward_once']) == 1,
                'Original layer5 attention backward count differs')
            count = (arrays['query_norm.Y'].shape[1] + 1023) // 1024
            require(capture.counts == {'Q': count, 'K': count}, 'Original rotary pieces differ')
            require(all(f'rope.{kind}.piece{i}.{gradient}' in arrays for kind in ('Q', 'K')
                for i in range(count) for gradient in ('gO', 'gI')), 'Original rotary gradients missing')
            path = output / f'rank{rank}.attention.safetensors'; save_file(arrays, str(path))
            write(output / f'rank{rank}.attention.json', {'schema': 'sft31_actual_attention_rope_capture_v1',
                'rank': rank, 'mode': mode, 'layouts': capture.layouts, 'configuration': capture.configuration,
                'records': capture.records, 'kernel_events': capture.kernel_events,
                'array_sha256': sha(path), 'array_bytes': sum(v.numel() * v.element_size() for v in arrays.values()),
                'diagnostic_timing': True, 'original_numerical_gate': False, 'training_quality': 'UNMEASURED',
                'whole_training_dram_gb_s': None,
                'limits': 'Original attention forward/backward and each original rotary piece run once; CPU snapshots and scoped profiler perturb scheduling. No same-implementation repeats, backend change or training-quality qualification.'})
    finally:
        if state:
            state['capture'].close()


def controller(output):
    source = load('sealed_backward_trace_controller', CONTROLLER)
    # Reuse its reviewed inherited-FD/lifetime/resource guard with only the new
    # plan and entrypoint. All previous source files remain immutable.
    source.PLAN = PLAN; source.__file__ = __file__
    source.controller(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--run', action='store_true')
    parser.add_argument('--_rank', choices=('control', 'candidate')); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args._rank:
        rank_run(args._rank, args.output)
    elif args.run:
        controller(args.output)
    else:
        print(json.dumps({'status': 'prepared_only', 'gpu_calls': 0, 'plan': str(PLAN)}))
