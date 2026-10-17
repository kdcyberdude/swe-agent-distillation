"""Bounded all-six operation screen before another expensive31B model load."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(label, provider=None):
    import gpu_queue
    import large_gspo_native_pack as packed
    directory = Path('/alex/gemma_swe_artifacts/large_gspo_20261015') / label
    directory.mkdir(parents=True, exist_ok=False)
    link = ROOT / 'benchmarks/results/training_perf/large_gspo_20261015'
    files = [Path(__file__).resolve(), HERE / 'large_gspo_native_pack.py', HERE / 'large_gspo_attention.py',
        HERE / 'gpu_queue.py', ROOT / 'benchmarks/gpu_setup/run.py', *packed.source_files()]
    if provider:
        files.append(HERE / 'large_gspo_split_attention.py')
    manifest = dict(label=label, kind='performance', gpus=list(range(6)), cpu_threads=12,
        worker_threads=2, max_ram_gib=48, timeout_seconds=300,
        environment={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'},
        command=[str(ROOT / 'benchmarks/.venv/bin/torchrun'), '--standalone', '--nproc-per-node=6', '--',
            str(Path(__file__).resolve()), '--output', '{output}', *(['--provider', provider] if provider else [])],
        source_sha256={str(p): sha(p) for p in files},
        decision='Isolated synthetic32768 attention operation on all0–5 after retained604s full-model learner screen. '
            'Compare efficient/flash SFT route with native-order dual-BF16 GEMM route. '
            'Variable-tail CPU contracts and unchanged2% FP64 gates precede full shape. '
            'Bound300s/12CPU/48GiB; no model load, generation, optimizer or whole-cycle MFU claim. '
            'Cheaper operation timing resolves the suspected global-D512 backward bottleneck before another expensive learner load.')
    if provider:
        manifest['decision'] = ('Split-key32 ATen global VJP screen on all six GPUs; local Flash unchanged. '
            'The exact installed PyTorch source shows grid=(key_splits,heads,batch); the previous one-split path '
            'ran eight blocks per group. This candidate permits parallel FP32 query-gradient accumulation. '
            'Predeclared2% FP64 accuracy and0.1% repeated-VJP relative-L2 limits; failures retained. '
            'Compare timings with unchanged retained operation-v3 controls. Bound300s/12CPU/48GiB; no model or MFU claim.')
    gpu_queue.validate(manifest)
    (directory / 'queue.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(link / label / 'queue.json')


def run(output, provider=None):
    rank = int(os.environ['LOCAL_RANK'])
    output.mkdir(parents=True, exist_ok=True)
    os.environ['RL_BASELINE_OUTPUT_ROOT'] = str(output)
    (output / 'run' / ('rank' + str(rank))).mkdir(parents=True, exist_ok=True)
    for name, suffix in [('TRITON_CACHE_DIR', 'triton'), ('CUDA_CACHE_PATH', 'cuda')]:
        os.environ[name] = str(output / ('rank' + str(rank)) / suffix)
    result = dict(rank=rank, passed=False, closed=False, synthetic=True, whole_cycle_MFU=False, operations=[])
    try:
        import torch
        import large_gspo_attention as attention
        import large_gspo_native_pack as packed
        import large_sft_attention as fused
        from gpu_queue import UUIDS
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.cuda.set_device(rank)
        result['GPU_UUID'] = str(torch.cuda.get_device_properties(rank).uuid)
        result['GPU_SM'] = list(torch.cuda.get_device_capability(rank))
        result['torch'] = dict(version=torch.__version__, git=torch.version.git_version, seed=3407+rank)
        assert result['GPU_UUID'].lower().removeprefix('gpu-') == UUIDS[rank].lower().removeprefix('gpu-')
        torch.manual_seed(3407 + rank)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        if provider:
            import large_gspo_split_attention
            providers = dict(split_key=large_gspo_split_attention.create(torch, enabled=True))
        else:
            providers = dict(sft_fused=fused.create(torch, enabled=True), native_pack=packed.create(torch, enabled=True))
        result['FP64_gates'] = attention.qualify(torch, providers[provider or 'native_pack'], 'cuda')
        result['repeatability'] = []
        for dim, heads, window in [(512, 4, None), (256, 16, 1024)]:
            operands = [torch.randn(1, h, 32768, dim, device='cuda', dtype=torch.bfloat16) / dim**.25
                        for h in (32, heads, heads)]
            incoming = torch.randn(1, 32768, 32, dim, device='cuda', dtype=torch.bfloat16)
            for name, core in providers.items():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.monotonic()
                with attention.strict(torch):
                    value = core.forward(*operands, window)
                torch.cuda.synchronize()
                middle = time.monotonic()
                with attention.strict(torch):
                    gradients = core.vjp(*operands, incoming, window)
                torch.cuda.synchronize()
                stop = time.monotonic()
                result['operations'].append(dict(provider=name, dim=dim, window=window, tokens=32768,
                    forward_seconds=middle-start, backward_seconds=stop-middle,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    finite=all(bool(torch.isfinite(v).all()) for v in (value, *gradients)),
                    scope='First full-shape operation wall, including launch/allocation; not a sustained training result'))
                if provider and window is None:
                    with attention.strict(torch):
                        repeated = core.vjp(*operands, incoming, window)
                    for a, b in zip(gradients, repeated, strict=True):
                        relative = float((a.float()-b.float()).norm()/a.float().norm().clamp_min(1e-30))
                        result['repeatability'].append(dict(relative_l2=relative, limit=.001,
                            exact=bool(torch.equal(a, b)), passed=relative <= .001))
                    del repeated
                del value, gradients
                (output / f'rank{rank}.json').write_text(json.dumps(result, indent=2) + '\n')
            del operands, incoming
        result['passed'] = (all(r['finite'] for r in result['operations'])
            and all(r['passed'] for r in result['repeatability']))
    except BaseException as error:
        result.update(error=str(error), traceback=traceback.format_exc())
    finally:
        result['closed'] = True
        (output / f'rank{rank}.json').write_text(json.dumps(result, indent=2) + '\n')
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--provider', choices=['split_key'])
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.provider)
    else:
        raise SystemExit(run(args.output, args.provider))
