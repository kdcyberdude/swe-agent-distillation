"""Bounded CPU checks of read-only hooks, checkpoint replay and original VJPs."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import time

import torch
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'sft31_layer_owner_backward_trace_v1.py'
spec = importlib.util.spec_from_file_location('backward_trace', SOURCE)
trace = importlib.util.module_from_spec(spec); spec.loader.exec_module(trace)
torch.set_num_threads(2); torch.set_num_interop_threads(1)


def execute(observe):
    calls = {'native_backward': 0, 'norm_backward': 0}
    class Native(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, spec):
            ctx.save_for_backward(w)
            return x @ w.T
        @staticmethod
        def backward(ctx, g):
            calls['native_backward'] += 1
            (w,) = ctx.saved_tensors
            return g @ w, None, None
    class Norm(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, stem, eps):
            ctx.save_for_backward(x, w)
            return x * w
        @staticmethod
        def backward(ctx, g):
            calls['norm_backward'] += 1
            x, w = ctx.saved_tensors
            return g * w, None, None, None
    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.activation = torch.nn.GELU()
        def forward(self, x):
            pieces = []
            for part in x.split(3, dim=1):
                def chunk(t):
                    a = Native.apply(t, weight, {'stem': 'mlp.gate'})
                    b = Native.apply(t, weight, {'stem': 'mlp.up'})
                    return self.activation(a) * b
                pieces.append(checkpoint(chunk, part, use_reentrant=False))
            return torch.cat(pieces, dim=1)
    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.mlp = MLP(); self.scalar = torch.ones(1, dtype=torch.double)
            class Attention(torch.nn.Module):
                def forward(self, x):
                    return x + x  # Internal attention adds must not be mislabeled as decoder residuals.
            self.attention = Attention()
        def forward(self, x):
            n = Norm.apply(x, scale, 'input', 1e-6)
            x = x + self.attention(n)
            x = x + self.mlp(x)
            return x * self.scalar
    generator = torch.Generator().manual_seed(7)
    weight = torch.randn((4, 4), generator=generator, dtype=torch.double) * .03
    scale = torch.randn((4,), generator=generator, dtype=torch.double) * .02
    x = torch.randn((1, 7, 4), generator=generator, dtype=torch.double).requires_grad_()
    incoming = torch.randn(x.shape, generator=generator, dtype=torch.double) * .01
    layers = [Layer(), Layer()]; boundaries = trace.Boundaries(torch)
    if observe:
        boundaries.primitive(Native, 'native', lambda rest: rest[0]['stem'])
        boundaries.primitive(Norm, 'norm', lambda rest: rest[0])
        for i, layer in enumerate(layers):
            name = f'layer{i + 4}'
            boundaries.module(layer, name, scoped=True)
            boundaries.module(layer.mlp, name + '.mlp', scoped=True)
            boundaries.module(layer.attention, name + '.attention', scoped=True)
            boundaries.module(layer.mlp.activation, name + '.mlp.activation')
    from contextlib import nullcontext
    with boundaries.mode() if observe else nullcontext():
        with torch.autograd.graph.save_on_cpu():
            value = x
            for layer in layers:
                value = layer(value)
        if observe:
            value.register_hook(boundaries.mark_backward)
        value.backward(incoming)
    if observe:
        assert not boundaries.stack
        arithmetic = [r for r in boundaries.records if r['kind'] == 'arithmetic']
        assert sum(r['node'].startswith('AddBackward') for r in arithmetic) == 4
        assert sum(r['scope'].endswith('.mlp') for r in arithmetic) == 6
        assert all(r['key'] + '.gO0' in boundaries.arrays for r in arithmetic)
        assert all(r['key'] + '.gI0' in boundaries.arrays for r in arithmetic)
        assert any(e['event'] == 'native_checkpoint_replay' for e in boundaries.order)
        assert calls == {'native_backward': 12, 'norm_backward': 2}
        try:
            boundaries.retain(next(iter(boundaries.arrays)), x)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Duplicate capture accepted')
        boundaries.close()
    return value.detach(), x.grad, calls, boundaries


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); started = time.monotonic()
    plain = execute(False); observed = execute(True)
    assert torch.equal(plain[0], observed[0]) and torch.equal(plain[1], observed[1])
    assert plain[2] == observed[2]
    tree = ast.parse(SOURCE.read_text())
    assert not any(isinstance(n, ast.Attribute) and n.attr == 'saved_tensors' for n in ast.walk(tree))
    assert not torch.cuda.is_initialized()
    trace.write(args.output, {'status': 'PASS', 'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'checks': ['Hooked/unhooked outputs and input gradients byte-exact',
            'Original backward count unchanged:12native+2norm, saved checkpoint tensor unpacked only by original',
            'Actual4residual adds+6three-chunk gated multiplies and branch gradients captured; attention-internal adds excluded',
            'Replay excluded from initial-forward snapshots; duplicate capture rejected; scope balanced',
            'Trace source never accesses saved_tensors; no CUDA initialized'],
        'cpu_cores': sorted(__import__('os').sched_getaffinity(0)),
        'elapsed_seconds': time.monotonic() - started,
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'actual_array_count': len(observed[3].arrays), 'gpu_calls': 0})
