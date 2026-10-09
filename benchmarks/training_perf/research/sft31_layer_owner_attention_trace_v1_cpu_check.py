"""CPU-only read-only attention/RoPE hook and original-checkpoint sanity gate."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import SimpleNamespace

import torch
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = HERE / 'sft31_layer_owner_attention_trace_v1.py'
sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
import gemma_tiled_efficient_training_v8 as attention
import qat_chunked_activations_policy_v1 as activations
from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb
spec = importlib.util.spec_from_file_location('actual_attention_trace', SOURCE)
trace = importlib.util.module_from_spec(spec); spec.loader.exec_module(trace)
torch.set_num_threads(2); torch.set_num_interop_threads(1)
apply_rotary_pos_emb = activations.chunked_rotary


def execute(output, observe):
    counter = {'backward': 0}
    class Original(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, module, mask, dropout, scaling, is_causal, bias, kwargs):
            ctx.save_for_backward(q, k, v)
            return q.transpose(1, 2).contiguous()
        @staticmethod
        def backward(ctx, incoming):
            counter['backward'] += 1
            q, k, v = ctx.saved_tensors
            return incoming.transpose(1, 2), torch.zeros_like(k), torch.zeros_like(v), *([None] * 7)
    original_class = attention._ReleasedInputsBackward; attention._ReleasedInputsBackward = Original
    class Norm(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.weight = torch.nn.Parameter(torch.ones(512, dtype=torch.bfloat16), requires_grad=False)
        def forward(self, x):
            return x * self.weight
    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.q_norm = Norm(); self.layer_idx = 5
            self.layer_type, self.v_proj, self.num_key_value_groups = 'full_attention', None, 8
            self.sliding_window, self.scaling = None, 1.0
        def forward(self, x, cos, sin):
            q = self.q_norm(x); k = q[:, :, :4]; v = k
            q = apply_rotary_pos_emb(q, cos, sin, unsqueeze_dim=2).transpose(1, 2)
            k = apply_rotary_pos_emb(k, cos, sin, unsqueeze_dim=2).transpose(1, 2)
            return attention.tiled_attention_forward(self, q, k, v.transpose(1, 2),
                SimpleNamespace(length=x.shape[1], window=None), scaling=1.0)[0]
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.text_model = torch.nn.Module()
            self.text_model.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Module()])
            self.text_model.layers[1].self_attn = Attn(); self.config = SimpleNamespace(_attn_implementation=attention.NAME)
        def forward(self, x, cos, sin):
            return checkpoint(self.text_model.layers[1].self_attn, x, cos, sin, use_reentrant=False)
    capture, original_profile = None, torch.profiler.profile
    def cpu_profile(**kwargs):
        kwargs['activities'] = [torch.profiler.ProfilerActivity.CPU]
        return original_profile(**kwargs)
    try:
        policy = Policy()
        if observe:
            capture = trace.AttentionCapture(torch, output, 3); capture.install(policy)
            torch.profiler.profile = cpu_profile  # CPU-only fixture never enables CUPTI/CUDA activity.
        g = torch.Generator().manual_seed(7)
        x = (torch.randn((1, 1025, 32, 512), generator=g) * .02).to(torch.bfloat16).requires_grad_()
        incoming = (torch.randn(x.shape, generator=g) * .01).to(torch.bfloat16)
        cos, sin = [torch.full((1, 1025, 512), value, dtype=torch.bfloat16) for value in (.75, .25)]
        with torch.autograd.graph.save_on_cpu():
            value = policy(x, cos, sin)
        value.backward(incoming)
        assert counter['backward'] == 1
        if capture:
            assert capture.counts == {'Q': 2, 'K': 2}
            assert all(f'rope.{kind}.piece{i}.{suffix}' in capture.arrays for kind in ('Q', 'K')
                for i in (0, 1) for suffix in ('gO', 'gI'))
            assert torch.equal(capture.arrays['attention.gQ'], incoming.transpose(1, 2).contiguous())
            assert torch.equal(capture.arrays['query_norm.gY'], x.grad)
            assert len([r for r in capture.records if r['kind'] == 'original_attention_backward_once']) == 1
            assert (output / 'rank3.attention-chrome.json').is_file()
        return value.detach().clone(), x.grad.clone(), counter
    finally:
        if capture:
            capture.close()
        torch.profiler.profile = original_profile; attention._ReleasedInputsBackward = original_class


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='attention-hooks-cpu-') as directory:
        a, b = execute(Path(directory), False), execute(Path(directory), True)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert not torch.cuda.is_initialized()
    assert not any(isinstance(n, ast.Attribute) and n.attr == 'saved_tensors' for n in ast.walk(ast.parse(SOURCE.read_text())))
    trace.write(args.output, {'status': 'PASS', 'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'checks': ['Observed/plain BF16 outputs/inputVJP byte-exact', 'Original custom backward exactlyonce with checkpoint/save_on_cpu replay',
            'Actual1024+1 Q/K RoPE piece forward/input/output gradient hooks observed',
            'Attention incoming/returned querygradient and live layouts retained',
            'Scoped CPU profiler event/Chrome API exercised; CUDA profiler/runtime not enabled',
            'Trace has no saved_tensors access; no CUDA initialized'],
        'resources': {'cores': sorted(__import__('os').sched_getaffinity(0)), 'math_threads': 2,
            'elapsed_seconds': time.monotonic() - started,
            'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024},
        'gpu_calls': 0, 'limits': 'Synthetic CPU topology checks hook/wrapper safety. It does not qualify actual CUDA/CUPTI kernels, original attention numeric accuracy, fullmodel or training quality.'})
