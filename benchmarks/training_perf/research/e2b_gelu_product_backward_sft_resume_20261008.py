"""Default-off GELU/product pilot around the selected E2B SFT entry."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e2b_compact_sft_resume_20261008 import load, sha


def install(MLP, torch, kernel, calls):
    original = MLP.forward

    def forward(module, value):
        supported = (torch.is_grad_enabled() and value.is_cuda
            and value.dtype == torch.bfloat16 and value.ndim == 3
            and value.shape[0] == 1 and 0 < value.shape[1] <= 8192
            and value.shape[-1] == module.hidden_size == 1536
            and module.intermediate_size in (6144, 12288)
            and module.config.hidden_activation == 'gelu_pytorch_tanh'
            and all(not weight.requires_grad and weight.is_cuda and weight.dtype == torch.bfloat16
                for weight in module.parameters()))
        if not supported:
            calls['native_unsupported'] += 1
            return original(module, value)
        gate = module.gate_proj(value)
        activation = module.act_fn(gate)
        up = module.up_proj(value)
        calls['forward_' + str(module.intermediate_size)] += 1
        return module.down_proj(kernel.product_from_activation(gate, up, activation))

    MLP.forward = forward
    return original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gelu-arm', choices=('native', 'fused'), required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'automatic_promotion': False}))
        return
    plan = json.loads(args.plan.read_text())
    if not plan['dispatch_admitted'] or plan['norm_arm'] != 'fused' or plan['gelu_arm'] != args.gelu_arm:
        raise ValueError('GELU/product pilot requires root admission and selected norm')
    for name, digest in plan['source_sha256'].items():
        if sha(name) != digest:
            raise ValueError('Frozen GELU/product source changed: ' + name)
    import torch
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP
    kernel = load(plan['gelu_kernel'], '_e2b_gelu_product_SFT_kernel')
    norm = load(plan['norm_entry'], '_e2b_gelu_product_selected_norm')
    original, calls = Gemma4TextMLP.forward, Counter()
    active, completed = args.gelu_arm == 'fused', False
    try:
        if active:
            install(Gemma4TextMLP, torch, kernel, calls)
        sys.argv = [plan['norm_entry'], '--run', '--plan', str(args.plan),
            '--norm-arm', 'fused', '--output', str(args.output)]
        norm.main()
        completed = True
    finally:
        Gemma4TextMLP.forward = original
        args.output.mkdir(parents=True, exist_ok=True)
        witness = {'schema': 'e2b_gelu_product_SFT_runtime_v1', 'rank': int(os.environ['LOCAL_RANK']),
            'gelu_arm': args.gelu_arm, 'completed': completed, 'candidate_active': active,
            'calls': dict(calls), 'plan_sha256': sha(args.plan), 'entry_sha256': sha(__file__),
            'kernel_sha256': sha(plan['gelu_kernel']), 'original_MLP_method_restored': True,
            'original_selected_norm_delegations': 1, 'original_SFT_source_forks': 0,
            'backward_arithmetic_native': not active, 'activation_projection_order_preserved': True, 'automatic_promotion': False}
        with (args.output / f'gelu-product-runtime-rank{witness["rank"]}.json').open('x') as stream:
            json.dump(witness, stream, indent=2, allow_nan=False); stream.write('\n')


if __name__ == '__main__':
    main()
