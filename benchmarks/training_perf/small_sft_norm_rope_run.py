"""Opt-in BF16 norm/RoPE SFT; --verify screens actual incoming gradients.

The verification mode is diagnostic and does not establish unobserved timing.
It checks one full actual Q/K case for every dimension/head geometry against
the original native operation and a chunked same-input FP64 reference.
"""
from pathlib import Path
import json
import os
import runpy
import sys


if __name__ == '__main__':
    import torch
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    import small_sft_norm_rope as fused
    import small_sft_norm_rope_probe as probe
    import small_sft_rmsnorm as native_rms
    from small_sft_frozen_embeddings import binding as embeddings

    verify = '--verify' in sys.argv
    if verify:
        sys.argv.remove('--verify')
    checks = {}
    original_kernels = fused.kernels
    if verify:
        forward_kernel, backward_kernel = original_kernels()
        norm = native_rms.create(torch, enabled=True)
        metrics = probe.load(Path(__file__).parent / 'research/sft_mfu_20261013/attention_probe.py', 'norm_rope_actual_metrics')

        class CheckedBackward:
            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    backward_kernel[grid](*args, **kwargs)
                    g, x, weight, cosine, sine, _, _, dx = args[:8]
                    _, tokens, heads, dim = x.shape
                    label = f'D{dim}H{heads}'
                    if label in checks:
                        return
                    oracle = probe.reference(torch, x, weight, cosine, sine, g)
                    with torch.enable_grad():
                        leaf = x.detach().requires_grad_(True)
                        native_y = gemma.apply_rotary_pos_emb(norm(leaf, weight, 1e-6), cosine, sine, unsqueeze_dim=2)
                        native_dx = torch.autograd.grad(native_y, leaf, g)[0]
                    y = torch.empty_like(x, memory_format=torch.contiguous_format)
                    stats = [torch.empty(tokens * heads, device=x.device, dtype=torch.float32) for _ in range(2)]
                    forward_kernel[(tokens * heads,)](x, weight, cosine, sine, y, *stats,
                        tokens, heads, dim, *x.stride()[1:3], cosine.stride(1), sine.stride(1), 1e-6,
                        num_warps=4, enable_fp_fusion=False)
                    actual = dict(Y=y.detach().cpu(), dX=dx.detach().cpu().transpose(1, 2))
                    native = dict(Y=native_y.detach().cpu(), dX=native_dx.detach().cpu().transpose(1, 2))
                    comparisons = {provider: {key: metrics.metrics(torch, values[key], oracle[key], key) for key in oracle}
                                   for provider, values in [('candidate', actual), ('native', native)]}
                    exact = {key: torch.equal(actual[key].contiguous().view(torch.uint8),
                                              native[key].contiguous().view(torch.uint8)) for key in actual}
                    checks[label] = dict(shape=list(x.shape), coordinates=x.numel(), native_byte_exact=exact,
                                         comparisons=comparisons,
                                         passed=all(row['passed'] for rows in comparisons.values() for row in rows.values()))
                    if not checks[label]['passed']:
                        raise RuntimeError('Actual-input norm/RoPE FP64 gate failed: ' + label)
                return launch

        fused.kernels = lambda: (forward_kernel, CheckedBackward())

    try:
        with embeddings(torch, gemma, enabled=True) as capacity, fused.binding(torch, gemma, enabled=True):
            runpy.run_path(str(Path(__file__).with_name('small_sft_bf16_balanced_run.py')), run_name='__main__')
    finally:
        fused.kernels = original_kernels
    if verify and set(checks) != {'D256H1', 'D256H8', 'D512H1', 'D512H8'}:
        raise RuntimeError('Actual Q/K geometry coverage incomplete')
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    (output / f"rank{os.environ['LOCAL_RANK']}.norm-rope.json").write_text(json.dumps(
        dict(diagnostic=verify, checks=checks, PLE_capacity=capacity,
             scope='BF16/F32 native-boundary Q/K fusion; PLE cache. Diagnostic mode includes actual full-length FP64/native forward/VJP checks.'),
        indent=2, allow_nan=False) + '\n')
