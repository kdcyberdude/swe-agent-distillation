"""Bounded local prefill operation screen; no actor or MFU admission."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import statistics
import time
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def prepare(label):
    import gpu_queue
    directory = Path('/alex/gemma_swe_artifacts/large_gspo_20261017') / label
    link = ROOT / 'benchmarks/results/training_perf/large_gspo_20261017'
    if not link.exists():
        link.symlink_to(directory.parent, target_is_directory=True)
    if link.resolve() != directory.parent:
        raise ValueError('Artifact link differs from the selected disk')
    (directory / 'source').mkdir(parents=True, exist_ok=False)
    paths = [Path(__file__), HERE / 'large_gspo_prefill.py',
             HERE / 'rl_baselines/qat_attention.py']
    for path in paths:
        shutil.copy2(path, directory / 'source' / path.name)
    visible = link / label
    plan = dict(label=label, source=str(visible / 'source'), tokens=[129, 1037, 31488],
        relative_l2_limit=.02, max_error_over_reference_rms_limit=.1,
        repeats=3, seed=3407, scope='Synthetic inference operation only; not model/quality/MFU admission')
    gpu_queue.write(directory / 'plan.json', plan, exclusive=True)
    sources = [Path(__file__), HERE / 'gpu_queue.py', ROOT / 'benchmarks/gpu_setup/run.py',
               visible / 'plan.json', *[visible / 'source' / path.name for path in paths]]
    manifest = dict(label=label, kind='performance', gpus=list(range(6)),
        cpu_threads=12, worker_threads=2, max_ram_gib=48, timeout_seconds=300,
        max_gpu_memory_mib={str(i): 12000 for i in range(6)},
        command=[str(ROOT / 'benchmarks/.venv/bin/torchrun'), '--standalone', '--nproc-per-node=6',
                 '--', str(Path(__file__)), '--plan', str(visible / 'plan.json'), '--output', '{output}'],
        environment={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'},
        source_sha256={str(path): gpu_queue.sha(path) for path in sources},
        decision='Large GSPO baseline spends200-240s in generation and320s learning; >50% needs both. '
            'Current local actor SDPA passes all31488 keys to each query512 tile. Exclude only keys '
            'masked from every query in the tile; preserve efficient SDPA/head8/query512/GQA order. '
            'CPU FP64/causal/window/tail contracts precede this300s/12CPU/48GiB all0-5 screen. '
            'Both routes must pass unchanged2% FP64 relative-L2 plus max-error0.1reference-RMS on '
            'selected full-context rows. Retain full-output native differences and three warm wall times. '
            'Synthetic results cannot qualify actor probabilities, learner quality or end-to-end MFU. '
            'No31B loading; normal output under10MiB, retained failed operands at most12GiB; GPU6 excluded.')
    gpu_queue.validate(manifest)
    gpu_queue.write(directory / 'queue.json', manifest, exclusive=True)
    return visible / 'queue.json'


def metric(torch, actual, expected, plan):
    if not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(expected).all()):
        return dict(finite=False, passed=False, reason='Nonfinite output or FP64 reference')
    error = (actual.double()-expected.double()).abs()
    rms = float(expected.double().square().mean().sqrt())
    relative = float(error.norm()/expected.double().norm().clamp_min(1e-30))
    maximum = float(error.max())
    finite = bool(torch.isfinite(actual).all())
    return dict(relative_l2=relative, reference_rms=rms, max_absolute=maximum,
        p99_absolute=float(torch.quantile(error.flatten(), .99)), finite=finite,
        passed=finite and relative <= plan['relative_l2_limit']
               and maximum <= plan['max_error_over_reference_rms_limit'] * rms)


def run(plan, output):
    rank = int(os.environ['LOCAL_RANK'])
    output.mkdir(parents=True, exist_ok=True)
    report = dict(rank=rank, passed=False, closed=False, operations=[], whole_cycle_MFU=False,
                  actor_admitted=False, plan=plan)
    def publish():
        (output / f'rank{rank}.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    try:
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from gpu_queue import UUIDS
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.cuda.set_device(rank)
        properties = torch.cuda.get_device_properties(rank)
        report.update(gpu_uuid=str(properties.uuid), gpu_sm=list(torch.cuda.get_device_capability(rank)),
                      torch_version=torch.__version__, torch_git=torch.version.git_version)
        if str(properties.uuid).lower().removeprefix('gpu-') != UUIDS[rank].lower().removeprefix('gpu-'):
            raise ValueError('Physical GPU UUID mismatch')
        torch.cuda.set_per_process_memory_fraction(10*2**30/properties.total_memory, rank)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.manual_seed(plan['seed'])
        spec = importlib.util.spec_from_file_location('pinned_gspo_prefill',
            Path(plan['source']) / 'large_gspo_prefill.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.NATIVE = Path(plan['source']) / 'qat_attention.py'
        audit = dict(qat_prefill_allocator_clears=0)
        native = module.native_route(torch, audit)
        with torch.no_grad():
            for length in plan['tokens']:
                q, k, v = [torch.randn(1, heads, length, 256, device=rank, dtype=torch.bfloat16)/4
                           for heads in (32, 16, 16)]
                positions = torch.arange(length, device=rank)
                mask = ((positions[None, :] <= positions[:, None]) &
                        (positions[None, :] > positions[:, None]-1024))[None, None]
                calls = dict(native=lambda: native(SimpleNamespace(is_causal=True), q, k, v,
                             mask, scaling=1.)[0], candidate=lambda: module.local_prefill(torch, q, k, v))
                # Full key context is retained in the FP64 oracle. Selected rows
                # cover the causal start, window boundary, tiles, middle and tail.
                selected = sorted({i for i in (0, 1, 128, 511, 512, 1023, 1024, length//2, length-1)
                                   if i < length})
                references = []
                with sdpa_kernel([SDPBackend.MATH]):
                    for head in range(0, 32, 8):
                        references.append(torch.nn.functional.scaled_dot_product_attention(
                            q[:, head:head+8, selected].double(),
                            k[:, head//2:(head+8)//2].double().repeat_interleave(2, 1),
                            v[:, head//2:(head+8)//2].double().repeat_interleave(2, 1),
                            attn_mask=mask[:, :, selected], scale=1.).transpose(1, 2))
                expected = torch.cat(references, dim=2)
                del references
                row = dict(tokens=length, selected_rows=selected, fp64={}, timing={})
                values = {}
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                    for name, callback in calls.items():
                        values[name] = callback()
                        row['fp64'][name] = metric(torch, values[name][:, selected], expected, plan)
                    difference = values['candidate'].float()-values['native'].float()
                    row['full_native_comparison'] = dict(exact=bool(torch.equal(values['candidate'], values['native'])),
                        relative_l2=float(difference.norm()/values['native'].float().norm().clamp_min(1e-30)),
                        max_absolute=float(difference.abs().max()),
                        different_elements=int(difference.ne(0).sum()), elements=difference.numel())
                    del difference, values, expected
                    row['passed'] = all(x['passed'] for x in row['fp64'].values())
                    report['operations'].append(row)
                    publish()
                    if not row['passed']:
                        torch.save(dict(query=q.cpu(), key=k.cpu(), value=v.cpu(), result=row),
                                   output / f'rank{rank}-failed-inputs.pt')
                        raise ValueError('Predeclared paired FP64 gate failed')
                    samples = {name: [] for name in calls}
                    for repeat in range(plan['repeats']):
                        for name in (list(calls) if repeat % 2 == 0 else list(reversed(calls))):
                            torch.cuda.synchronize()
                            start = time.monotonic()
                            value = calls[name]()
                            torch.cuda.synchronize()
                            samples[name].append(time.monotonic()-start)
                            del value
                    row['timing'] = {name: dict(wall_seconds=times, median_seconds=statistics.median(times))
                                     for name, times in samples.items()}
                    row['speedup'] = statistics.median(samples['native'])/statistics.median(samples['candidate'])
                publish()
                del q, k, v, mask, positions
        report.update(passed=True, native_audit=audit)
    except BaseException as error:
        report.update(error=str(error), traceback=traceback.format_exc())
    finally:
        report['closed'] = True
        publish()
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.prepare:
        print(prepare(args.prepare))
    else:
        raise SystemExit(run(json.loads(args.plan.read_text()), args.output))
