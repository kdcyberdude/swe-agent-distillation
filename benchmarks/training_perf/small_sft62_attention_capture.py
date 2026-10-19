"""Observe one native local VJP and fast-device RMS operands; never replace results."""
from contextlib import contextmanager
import hashlib
import json

import small_sft_residual_rms_capture as rms


def digest(torch, value):
    return hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


class Capture:
    def __init__(self, torch, *, rank, output):
        self.torch, self.rank, self.output = torch, rank, output
        self.values, self.layout = {}, []
        self.rms = rms.Capture(torch) if rank == 0 else None
        self.calls = 0

    def attach(self, policy):
        if self.rms is None:
            return
        policy = policy.module if hasattr(policy, 'module') else policy
        layer = policy.text_model.layers[34]
        for role in rms.ROLES:
            self.rms.handles.append(getattr(layer, role).register_forward_hook(self.rms.norm(role)))
        self.rms.handles.append(layer.per_layer_input_gate.register_forward_pre_hook(self.rms.gate))

    def call(self, original, *args, **kwargs):
        result = original(*args, **kwargs)
        self.calls += 1
        if self.rank not in (0, 2) or self.values:
            return result
        torch = self.torch
        if (len(args) != 14 or args[6:8] != (None, None) or args[10:12] != (0., True)
                or kwargs != dict(scale=1., window_size_left=511, window_size_right=0)
                or args[1].ndim != 4 or tuple(args[1].shape[::3]) != (1, 256)
                or args[1].shape[2] != 8):
            raise ValueError('Original unpadded local512 eight-head D256 backward required')
        names = ('G', 'Q', 'K', 'V', 'Y', 'LSE', 'seed', 'offset', 'dQ', 'dK', 'dV')
        tensors = (*args[:6], *args[12:14], *result)
        for name, value in zip(names, tensors):
            cpu = value.detach().cpu().contiguous()
            if not torch.isfinite(cpu).all():
                raise ValueError('Nonfinite actual local operand: '+name)
            self.layout.append(dict(name=name, shape=list(value.shape), stride=list(value.stride()),
                                    dtype=str(value.dtype), device=value.device.type))
            if name in ('K', 'V'):
                first = cpu[:, :, :1]
                if not torch.equal(cpu.view(torch.uint8), first.expand_as(cpu).contiguous().view(torch.uint8)):
                    raise ValueError('Original repeated KV must be byte-identical')
                cpu = first
            self.values[name] = cpu.contiguous().clone()
        # Preserve the exact original outputs and all gradient edges.
        return result

    @contextmanager
    def binding(self):
        original = self.torch.ops.aten._flash_attention_backward
        def observed(*args, **kwargs):
            return self.call(original, *args, **kwargs)
        self.torch.ops.aten._flash_attention_backward = observed
        try:
            yield
        finally:
            if self.torch.ops.aten._flash_attention_backward is not observed:
                raise RuntimeError('Attention observer ownership changed')
            self.torch.ops.aten._flash_attention_backward = original

    def close(self):
        from safetensors.torch import save_file
        self.output.mkdir(parents=True, exist_ok=True)
        complete = bool(self.values) if self.rank in (0, 2) else self.calls > 0
        if self.values:
            save_file(self.values, str(self.output/f'rank{self.rank}.local33.safetensors'))
        rms_complete = None
        if self.rms is not None:
            rms_complete = self.rms.complete()
            self.rms.close()
            if self.rms.values:
                save_file(self.rms.values, str(self.output/'rank0.rms34.safetensors'))
        report = dict(complete=complete, rank=self.rank, native_calls=self.calls,
            layout=self.layout, KV_lossless_single_head_storage=True,
            tensors={k:dict(shape=list(v.shape), sha256=digest(self.torch, v)) for k,v in self.values.items()},
            RMS_complete=rms_complete,
            RMS_shapes=self.rms.shapes if self.rms else None,
            RMS_indices=self.rms.indices.tolist() if self.rms and self.rms.indices is not None else None,
            scope='First native local backward after global34, expected local33. Full represented operands and all three original VJPs, no pruning or replacement. Fast-device layer34 RMS samples are separate numerical evidence. CPU copies perturb timing; no performance qualification.')
        (self.output/f'rank{self.rank}.attention-capture.json').write_text(json.dumps(report, indent=2)+'\n')
