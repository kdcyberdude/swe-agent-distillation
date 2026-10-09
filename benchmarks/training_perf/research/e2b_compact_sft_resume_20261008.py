"""Default-off matched E2B SFT entry for compact SM89 local backward.

The sealed SFT worker owns inputs, optimizer, checkpointing and native heldout
scoring. Both arms preload the same frozen native extensions. Only the compact
arm overrides WindowPackedPointerAV.backward, after checking each live layout.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', choices=('selected', 'compact'), required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    for path, expected in plan['source_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Pinned source changed: ' + path)
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'arm': args.arm, 'GPU_calls': 0,
                          'decision': plan['decision']}))
        return
    if not plan['dispatch_admitted']:
        raise ValueError('This preparation plan has no GPU dispatch admission')
    if (os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != plan['uuids']
            or os.environ.get('WORLD_SIZE') != '6'):
        raise ValueError('Matched SFT requires the six ordered lease UUIDs')
    import torch
    import window_attention
    import window_softmax
    import window_vjp
    native_softmax = load(plan['native_libraries']['e2b_window_softmax'], 'e2b_window_softmax')
    native_vjp = load(plan['native_libraries']['e2b_window_vjp'], 'e2b_window_vjp')
    window_softmax.extension = lambda: native_softmax
    window_vjp.extension = lambda: native_vjp
    observed = {'arm': args.arm, 'plan_sha256': sha(args.plan), 'backward_calls': 0,
                'live_layouts': [], 'scope': 'Only SM89 local pointer attention backward'}
    library = None

    def backward(ctx, incoming):
        nonlocal library
        query, key, value, probability32 = ctx.saved_tensors
        tokens = query.shape[-2]
        gradient = incoming.transpose(1, 2)
        if (not 7168 < tokens <= 8192 or query.shape != (1, 8, tokens, 256)
                or query.stride()[1:] != (256, 2048, 1)
                or gradient.shape != query.shape or gradient.stride()[1:] != query.stride()[1:]
                or key.shape != (1, 1, tokens, 256) or value.shape != key.shape
                or not key.is_contiguous() or not value.is_contiguous()
                or any(t.dtype != torch.bfloat16 or t.device != query.device
                       for t in (query, key, value, gradient))
                or torch.cuda.get_device_capability(query.device) != (8, 9)
                or not all(getattr(ctx, flag, False) for flag in
                           ('pointer_av', 'packed_av', 'packed_vjp', 'packed_dp'))):
            raise ValueError('Live compact backward layout is outside retained component scope')
        if library is None:
            from e2b_compact_attention_cuda_resume_20261008 import load_library
            library = load_library()
        observed['backward_calls'] += 1
        layout = {'tokens': tokens, 'query_stride': list(query.stride()),
                  'incoming_stride': list(incoming.stride())}
        if layout not in observed['live_layouts']:
            observed['live_layouts'].append(layout)
        value_heads = library.kv_gradient(probability32, gradient[0], tokens, False)
        dp = window_attention.packed_gradient(gradient, value)
        ds = library.compact_backward(probability32, dp.contiguous(), tokens)
        query_gradient = library.query_gradient(ds, key, tokens)
        key_heads = library.kv_gradient(ds, query[0], tokens, True)
        return (query_gradient, key_heads.reshape(1, 1, 8, tokens, 256).sum(2),
                value_heads.reshape(1, 1, 8, tokens, 256).sum(2), None)

    if args.arm == 'compact':
        window_attention.WindowPackedPointerAV.backward = staticmethod(backward)
    worker = load(plan['sft_worker'], '_e2b_compact_sealed_sft')
    sys.argv = [plan['sft_worker'], *[str(args.output) if item == '{output}' else item
                                   for item in plan['sft_arguments']]]
    observed['rank'] = int(os.environ['LOCAL_RANK'])
    observed['actual_original_SFT_argv'] = sys.argv[1:]
    try:
        worker.main()
        rank = int(os.environ['LOCAL_RANK'])
        if (args.arm == 'compact' and torch.cuda.get_device_capability(rank) == (8, 9)
                and not observed['backward_calls']):
            raise ValueError('Compact arm did not execute on an admitted SM89 rank')
        observed['completed'] = True
    finally:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f"compact-runtime-rank{os.environ['LOCAL_RANK']}.json").write_text(
            json.dumps(observed, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
