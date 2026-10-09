"""Bounded read-only current batch0 capture, GPU clones then deferred serialization.

No saved-tensor unpack, autograd replay, arithmetic replacement or per-op CPU copy.
All-rank layer9 q.B contributions precede leaf accumulation/FSDP reduction. Rank3
adds selected layer9/11 boundaries; cloned lifetimes/scheduling remain diagnostic.
"""
import hashlib
import json
from pathlib import Path


def require(value, reason):
    if not value:
        raise RuntimeError(reason)


def layout(tensor):
    return {'shape': list(tensor.shape), 'stride': list(tensor.stride()),
        'storage_offset': tensor.storage_offset(), 'data_pointer_mod256': tensor.data_ptr() % 256,
        'dtype': str(tensor.dtype), 'device': str(tensor.device)}


class Capture:
    def __init__(self, rank, mode, output, plan):
        self.rank, self.mode, self.output, self.plan = rank, mode, Path(output), plan
        self.active, self.backward, self.policy_calls = False, False, 0
        self.arrays, self.records, self.events, self.counts = {}, [], [], {}
        self.bytes, self.handles, self.restore, self.leaf_ids = 0, [], [], set()

    def key(self, name):
        phase = 'initial_forward' if not self.backward else 'checkpoint_recompute'
        prefix = phase + '.' + name
        count = self.counts.get(prefix, 0); self.counts[prefix] = count + 1
        return prefix + f'.call{count}'

    def retain(self, key, tensor):
        import torch
        require(key not in self.arrays and tensor.device.type == 'cuda'
            and tensor.dtype == torch.bfloat16 and not hasattr(tensor, 'to_local'),
            'Expected distinct actual unsharded CUDA BF16 tensor: ' + key)
        size = tensor.numel() * tensor.element_size()
        cap = self.plan['capture']['GPU_clone_cap_bytes'][str(self.rank)]
        require(self.bytes + size <= cap, 'Bounded capture clone budget exceeded')
        before = layout(tensor)
        self.arrays[key] = tensor.detach().clone(memory_format=torch.contiguous_format)
        self.bytes += size
        self.records.append({'key': key, 'actual_layout': before, 'clone_bytes': size,
            'phase_at_observation': 'backward_or_recompute' if self.backward else 'initial_forward'})

    def gradient(self, key):
        def observe(value):
            self.events.append({'event': 'tensor_gradient', 'key': key})
            self.retain(key, value)
            return None
        return observe

    def mark_backward(self, gradient):
        self.backward = True
        self.events.append({'event': 'policy_backward_enter'})
        return None

    def module(self, module, name, role='boundary'):
        pending = []
        def before(module, args, kwargs):
            key = self.key(name) if self.active else None
            pending.append(key)
            if key is None:
                return
            tensor = args[0] if args else kwargs['hidden_states']
            self.retain(key + '.X', tensor)
            if role in ('lora_A', 'lora_B') and not self.backward and self.counts['initial_forward.' + name] == 1:
                self.retain(name + '.initial_weight', module.weight)
            if role == 'lora_B' and not self.backward:
                weight = module.weight
                require(tuple(weight.shape) == (8192, 32) and weight.is_leaf
                    and not hasattr(weight, 'to_local'), 'Actual full q.B leaf before FSDP reduction required')
                if id(weight) not in self.leaf_ids:
                    require(not self.leaf_ids, 'One actual unsharded q.B leaf identity across chunks')
                    self.leaf_ids.add(id(weight))
                    def leaf(gradient):
                        require(tuple(gradient.shape) == (8192, 32), 'Leaf gradient was already sharded')
                        self.events.append({'event': 'qB_full_leaf_pre_accumulation', 'key': 'qB.full_leaf_gradient'})
                        self.retain('qB.full_leaf_gradient', gradient)
                        return None
                    self.handles.append(weight.register_hook(leaf))
            if role == 'boundary' and not self.backward and tensor.requires_grad:
                self.handles.append(tensor.register_hook(self.gradient(key + '.gX_accumulated')))
        def after(module, args, kwargs, value):
            key = pending.pop()
            if key is None or value is None:  # Non-reentrant replay may stop within the operation.
                return
            tensor = value[0] if isinstance(value, tuple) else value
            self.retain(key + '.Y', tensor)
            if self.backward:
                return
            if role == 'boundary' and tensor.requires_grad:
                self.handles.append(tensor.register_hook(self.gradient(key + '.gY')))
            if role == 'lora_B':
                node = tensor.grad_fn
                path = []
                while type(node).__name__ in ('UnsafeViewBackward0', 'ViewBackward0', 'AliasBackward0'):
                    path.append(type(node).__name__)
                    require(len(node.next_functions) == 1, 'Unsupported Linear output graph')
                    node = node.next_functions[0][0]
                require(type(node).__name__ == 'MmBackward0' and len(node.next_functions) == 2,
                    'Pinned bias-free BF16 Linear MmBackward0 required')
                self.events.append({'event': 'qB_original_mm_node_registered', 'key': key, 'view_path': path})
                def local(grad_inputs, grad_outputs):
                    require(len(grad_inputs) == 2 and len(grad_outputs) == 1
                        and tuple(grad_inputs[1].shape) == (32, 8192), 'Actual Linear local weight-gradient shape changed')
                    self.events.append({'event': 'qB_chunk_mm_backward', 'key': key})
                    self.retain(key + '.actual_mm_gO', grad_outputs[0])
                    self.retain(key + '.actual_chunk_weight_gradient', grad_inputs[1].transpose(0, 1))
                    return None
                self.handles.append(node.register_hook(local))
        self.handles += [module.register_forward_pre_hook(before, with_kwargs=True),
            module.register_forward_hook(after, with_kwargs=True, always_call=True)]

    def native(self, native):
        import torch
        from torch.overrides import TorchFunctionMode
        original_forward, original_backward = native.NativeMarlinFixedBase.forward, native.NativeMarlinFixedBase.backward
        target = 'model.language_model.layers.9.self_attn.q_proj'
        capture = self
        def forward(ctx, inputs, weight, spec):
            value = original_forward(ctx, inputs, weight, spec)
            if self.active and spec['stem'] == target:
                key = self.key('native.layer9.q')
                ctx._read_only_capture_key = key
                self.retain(key + '.X', inputs); self.retain(key + '.Y', value)
                phase = 'initial_forward' if not self.backward else 'checkpoint_recompute'
                if phase + '.native.layer9.weight' not in self.arrays:
                    self.retain(phase + '.native.layer9.weight', weight)
            return value
        class WeightAtOriginalMatmul(TorchFunctionMode):
            def __init__(self, key):
                super().__init__(); self.key, self.calls = key, 0
            def __torch_function__(self, func, types, args=(), kwargs=None):
                result = func(*args, **(kwargs or {}))
                if getattr(func, '__name__', '') == 'matmul':
                    require(len(args) == 2 and tuple(args[1].shape) == (8192, 5376), 'Original native input-VJP matrix changed')
                    self.calls += 1
                    capture.retain(self.key + '.weight_at_original_matmul', args[1])
                return result
        def backward(ctx, gradient):
            key = getattr(ctx, '_read_only_capture_key', None)
            if key is None:
                return original_backward(ctx, gradient)
            self.events.append({'event': 'native_original_backward_enter', 'key': key})
            # The original alone consumes its saved weight; the mode observes the
            # argument at its existing matmul call, after the original saved unpack.
            observer = WeightAtOriginalMatmul(key)
            with observer:
                result = original_backward(ctx, gradient)
            require(observer.calls == 1, 'Original native VJP must execute exactly one matmul')
            self.retain(key + '.gO', gradient); self.retain(key + '.gI', result[0])
            self.events.append({'event': 'native_original_backward_exit', 'key': key})
            return result
        native.NativeMarlinFixedBase.forward = staticmethod(forward)
        native.NativeMarlinFixedBase.backward = staticmethod(backward)
        self.restore.append(lambda: (setattr(native.NativeMarlinFixedBase, 'forward', staticmethod(original_forward)),
            setattr(native.NativeMarlinFixedBase, 'backward', staticmethod(original_backward))))

    def install(self, policy, native):
        import torch
        def enter(module, args):
            self.policy_calls += 1
            require(self.policy_calls <= 2, 'Only warmup plus measured batch0 policy forward supported')
            self.active, self.backward = self.policy_calls == 2, False
            if self.active:
                self.events.append({'event': 'measured_batch0_policy_enter', 'input_layout': layout(args[0])})
        def leave(module, args, output):
            if self.active:
                self.handles.append(output.register_hook(self.mark_backward))
        self.handles += [policy.register_forward_pre_hook(enter), policy.register_forward_hook(leave)]
        q = policy.text_model.layers[9].self_attn.q_proj
        require(type(q.lora_A) is type(q.lora_B) is torch.nn.Linear and q.scaling == 2
            and q.lora_A.bias is None and q.lora_B.bias is None
            and q._original_forward.__name__ == 'bf16_lora_forward', 'Original BF16 q LoRA formula required')
        self.module(q.lora_A, 'layer9.q.lora_A', 'lora_A')
        self.module(q.lora_B, 'layer9.q.lora_B', 'lora_B')
        if self.rank == 3:
            for index in (9, 11):
                layer = policy.text_model.layers[index]
                for module, name in ((layer.input_layernorm, 'input_norm'), (layer.self_attn.q_proj, 'q'),
                                     (layer.self_attn.q_norm, 'q_norm'), (layer.self_attn, 'attention')):
                    self.module(module, f'layer{index}.' + name)
            self.native(native)

    def finish(self):
        import torch
        from safetensors.torch import save_file
        require(self.policy_calls == 2 and self.counts.get('initial_forward.layer9.q.lora_B') == 2
            and len([e for e in self.events if e['event'] == 'qB_chunk_mm_backward']) == 2
            and 'qB.full_leaf_gradient' in self.arrays, 'Incomplete original two-chunk/pre-reduction trace')
        for handle in self.handles:
            handle.remove()
        for restore in reversed(self.restore):
            restore()
        torch.cuda.synchronize()  # After original row/state publication and NCCL destroy.
        values = {key: tensor.cpu() for key, tensor in self.arrays.items()}
        self.arrays.clear()
        path = self.output / f'rank{self.rank}.gradient-capture.safetensors'
        save_file(values, str(path))
        digests = {key: hashlib.sha256(memoryview(value.view(torch.uint8).numpy())).hexdigest() for key, value in values.items()}
        report = {'schema': 'sft31_gpu_layout_current_batch0_gradient_capture_v1', 'rank': self.rank, 'mode': self.mode,
            'records': self.records, 'events': self.events, 'call_counts': self.counts,
            'GPU_clone_bytes': self.bytes, 'tensor_sha256': digests,
            'source_sha256': self.plan['source_sha256'], 'diagnostic_timing': True,
            'first_forward_vs_checkpoint_recompute_explicit': True,
            'pre_reduction_scope': 'Actual unsharded q.B leaf gradient hook before AccumulateGrad and FSDP reduction; actual MmBackward0 per-chunk contributions recorded separately.',
            'limits': 'CUDA clones and Python hooks change allocations, lifetimes and scheduling. No per-op host synchronization/copy/hash/finite norm, but this diagnostic cannot prove an uninstrumented race absent. Module input gradients are accumulated tensor gradients, not isolated branches. Selected rank3 boundaries are not a globally exhaustive first-operator search.',
            'training_quality': None, 'training_bandwidth': None}
        with (self.output / f'rank{self.rank}.gradient-capture.json').open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
