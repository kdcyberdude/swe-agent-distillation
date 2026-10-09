"""Default-off norm pilot around the selected compact/pointer SFT entry.

The native arm leaves RMSNorm unchanged. The candidate uses the admitted
operation only during gradient-enabled training; native held-out scoring uses
the original method. No installation or best-configuration selection occurs.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e2b_compact_sft_resume_20261008 import load, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--norm-arm', choices=('native', 'fused'), required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0,
                          'automatic_promotion': False}))
        return
    if not plan['dispatch_admitted']:
        raise ValueError('Norm training pilot requires root admission')
    for path, digest in plan['source_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Frozen norm pilot source changed: ' + path)
    import torch
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    fused = load(plan['norm_kernel'], '_e2b_fused_norm_sft_kernel')
    composition = load(plan['composition_entry'], '_e2b_fused_norm_sft_composition')
    original = Gemma4RMSNorm.forward
    rank = int(os.environ['LOCAL_RANK'])
    active = args.norm_arm == 'fused' and rank in plan['norm_candidate_ranks']
    calls = Counter()

    class Norm(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, weight, eps):
            output, mean, rstd = fused.forward(value, weight, eps)
            ctx.with_scale = weight is not None
            ctx.save_for_backward(value, mean, rstd, *(() if weight is None else (weight,)))
            return output

        @staticmethod
        def backward(ctx, incoming):
            value, mean, rstd, *weights = ctx.saved_tensors
            weight = weights[0] if ctx.with_scale else None
            key = f'{value.shape[-1]}_scale{int(ctx.with_scale)}'
            calls['backward_' + key] += 1
            return fused.backward(value, incoming.contiguous(), weight, mean, rstd), None, None

    def forward(module, value):
        if not torch.is_grad_enabled():
            calls['native_no_grad'] += 1
            return original(module, value)
        weight = module.weight if module.with_scale else None
        width = value.shape[-1]
        supported = (value.is_cuda and value.dtype == torch.bfloat16 and value.is_contiguous()
                     and module.eps == 1e-6 and width in (256, 512, 1536)
                     and (weight is not None or width == 256)
                     and (weight is None or (not weight.requires_grad
                          and weight.dtype == torch.bfloat16 and weight.is_contiguous())))
        if not supported:
            calls['native_unsupported'] += 1
            return original(module, value)
        calls[f'forward_{width}_scale{int(weight is not None)}'] += 1
        return Norm.apply(value, weight, module.eps)

    completed = False
    try:
        if active:
            Gemma4RMSNorm.forward = forward
        sys.argv = [plan['composition_entry'], '--run', '--plan', str(args.plan),
                    '--arm', 'compact', '--output', str(args.output)]
        composition.main()
        completed = True
    finally:
        Gemma4RMSNorm.forward = original
        args.output.mkdir(parents=True, exist_ok=True)
        witness = {'schema': 'e2b_fused_norm_SFT_runtime_v1', 'rank': rank,
                   'norm_arm': args.norm_arm, 'completed': completed,
                   'plan_sha256': sha(args.plan), 'entry_sha256': sha(__file__),
                   'kernel_sha256': sha(plan['norm_kernel']), 'candidate_active': active,
                   'calls': dict(calls), 'original_norm_method_restored': True,
                   'original_composition_delegations': 1,
                   'original_SFT_source_forks': 0,
                   'heldout_no_grad_uses_original_norm': True,
                   'unscaled512_uses_original_norm': True,
                   'automatic_promotion': False}
        with (args.output / f'fused-norm-runtime-rank{rank}.json').open('x') as stream:
            json.dump(witness, stream, indent=2, allow_nan=False)
            stream.write('\n')


if __name__ == '__main__':
    main()
