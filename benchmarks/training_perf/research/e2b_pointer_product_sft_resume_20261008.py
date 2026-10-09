"""Default-off selected E2B SFT with shared-K/V pointer QK and dP.

The old native window softmax, dense backward and GQA sums remain sealed.
Only the original QK/dP tile materialization is replaced. A short matched
trajectory verifies real-training arithmetic after the byte-exact component.
"""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from e2b_compact_sft_resume_20261008 import load, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', choices=('selected', 'pointer'), required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    for path, expected in plan['source_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Pinned pointer-product source changed: ' + path)
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'arm': args.arm}))
        return
    if not plan['dispatch_admitted']:
        raise ValueError('Pointer-product SFT preparation is not admitted')
    if (os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != plan['uuids']
            or os.environ.get('WORLD_SIZE') != '6'):
        raise ValueError('The six ordered training UUIDs must be exclusively leased')
    import torch
    import window_attention
    import window_softmax
    import window_vjp
    native_softmax = load(plan['native_libraries']['e2b_window_softmax'], 'e2b_window_softmax')
    native_vjp = load(plan['native_libraries']['e2b_window_vjp'], 'e2b_window_vjp')
    window_softmax.extension = lambda: native_softmax
    window_vjp.extension = lambda: native_vjp
    library = None
    observed = {'arm': args.arm, 'plan_sha256': sha(args.plan),
                'rank': int(os.environ['LOCAL_RANK']), 'QK_calls': 0, 'dP_calls': 0,
                'live_layouts': [], 'backward': 'Original dense pointer-AV backward'}

    def product(operand, shared, operation):
        nonlocal library
        tokens = operand.shape[-2]
        if (operand.shape != (8, tokens, 256) or operand.stride() != (256, 2048, 1)
                or shared.shape != (1, 1, tokens, 256) or not shared.is_contiguous()
                or operand.dtype != torch.bfloat16 or shared.dtype != torch.bfloat16
                or operand.device != shared.device or not 7168 < tokens <= 8192
                or torch.cuda.get_device_capability(operand.device) != (8, 9)):
            raise ValueError('Live QK/dP product is outside the admitted component scope')
        if library is None:
            from e2b_pointer_qk_dp_resume_20261008 import load_library
            library = load_library()
        observed[operation + '_calls'] += 1
        layout = {'operation': operation, 'tokens': tokens, 'operand_stride': list(operand.stride())}
        if layout not in observed['live_layouts']:
            observed['live_layouts'].append(layout)
        return library.product(operand, shared, tokens)

    def packed(query, key, value, attention_mask, width):
        tokens = query.shape[-2]
        if (width != 577 or query.shape != (1, 8, tokens, 256)
                or key.shape != value.shape or attention_mask.shape != (1, 1, tokens, tokens)
                or attention_mask.dtype != torch.bfloat16):
            raise ValueError('Only the sealed local pointer-AV forward is admitted')
        tail, blocks = (-tokens) % 64, (tokens + 63) // 64
        scores = product(query[0], key, 'QK')
        # These are the original mask indices and BF16 causal512 boundary.
        origin = torch.arange(blocks, device=query.device)[:, None] * 64
        qindex = origin + torch.arange(64, device=query.device)[None, :]
        kindex = origin - 512 + torch.arange(width, device=query.device)[None, :]
        mask = attention_mask[0, 0, qindex.clamp_max(tokens - 1)[:, :, None],
                              kindex.clamp(0, tokens - 1)[:, None, :]]
        valid = ((kindex[:, None, :] >= 0) & (kindex[:, None, :] < tokens)
                 & (kindex[:, None, :] <= qindex[:, :, None])
                 & (kindex[:, None, :] > qindex[:, :, None] - 512))
        mask = mask.masked_fill(~valid, torch.finfo(torch.bfloat16).min)
        # The sealed selected caller uses pointer_av directly from original V.
        return scores, None, mask, tail

    def packed_gradient(gradient, value):
        if gradient.shape[:2] != (1, 8):
            raise ValueError('Only the original local per-head incoming gradient is admitted')
        return product(gradient[0], value, 'dP')

    if args.arm == 'pointer':
        window_attention.packed = packed
        window_attention.packed_gradient = packed_gradient
    worker = load(plan['sft_worker'], '_e2b_pointer_product_sealed_sft')
    sys.argv = [plan['sft_worker'], *[str(args.output) if item == '{output}' else item
                                   for item in plan['sft_arguments']]]
    observed['actual_original_SFT_argv'] = sys.argv[1:]
    try:
        worker.main()
        rank = observed['rank']
        if args.arm == 'pointer' and torch.cuda.get_device_capability(rank) == (8, 9):
            if not observed['QK_calls'] or not observed['dP_calls']:
                raise ValueError('Both pointer products must execute on every SM89 rank')
        observed['completed'] = True
    finally:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f'pointer-product-runtime-rank{observed["rank"]}.json').write_text(
            json.dumps(observed, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
