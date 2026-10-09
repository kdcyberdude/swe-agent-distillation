"""Held exact native-v8 versus GPU-accumulation fixture/FP32 numerical screen."""
import argparse
from contextlib import contextmanager
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import threading
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-current-attention8-qualified-fixture-resume-20261009-'
PREP = HERE / (PREFIX + 'operation-preparation-v3.json')
AP = HERE / (PREFIX + 'operation-admitted-plan-v3.json')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pinned(item):
    path = Path(item['path'])
    require(path.stat().st_size == item['bytes'] and digest(path) == item['sha256'],
            'Exact pinned source/fixture: ' + str(path))


def admission(path):
    require(Path(path).resolve() == AP, 'Exact root operation plan')
    prep, plan = (json.loads(p.read_text()) for p in (PREP, path))
    require(prep['default_off'] and not prep['dispatch_allowed']
            and not plan['default_off'] and plan['dispatch_allowed'], 'Explicit root operation admission')
    require(set(plan) == set(prep) | {'root_source_admission', 'capture_join'}, 'Only reviewed runtime capture join')
    require(all(plan[k] == v for k, v in prep.items() if k not in ('default_off', 'dispatch_allowed')),
            'Protected source, numerical policy and operation costs')
    for item in plan['sources']:
        pinned(item)
    pinned(plan['root_source_admission'])
    join = plan['capture_join']
    require(set(join) == {'root_capture_review', 'outer_receipt', 'metadata'} and set(join['metadata']) == {'local', 'global'},
            'Both actual native control fixtures and closed capture provenance')
    pinned(join['root_capture_review'])
    pinned(join['outer_receipt'])
    require(json.loads(Path(join['outer_receipt']['path']).read_text())['exit_code'] == 0,
            'Closed source/lease-qualified capture job')
    for kind, item in join['metadata'].items():
        pinned(item)
        meta = json.loads(Path(item['path']).read_text())
        require(meta['completed'] and meta['mode'] == 'control' and meta['rank'] == 1
                and meta['source_repetition'] == 1 and meta['source_batch_index'] == 0
                and meta['global_target_tokens'] == 417 and meta['kind'] == kind,
                'Original qualified grouped control update1 fixture')
        require(meta['source_sha256'] == prep['native_v8_sha256'] and meta['scaling'] == 1.0
                and meta['dropout'] == 0.0 and meta['mask_length'] == 1924
                and meta['window'] == (1024 if kind == 'local' else None)
                and meta['other_caller_arguments'] == {'position_ids': {'type': 'Tensor'}}
                and meta['module_is_causal'] is True
                and meta['mask_window'] == meta['window']
                and meta['groups'] == 32 // meta['tensors']['K']['shape'][1],
                'Exact native contract and complete caller-scalar join')
        require(set(meta['tensors']) == {'Q', 'K', 'V', 'Y', 'gO', 'gQ', 'gK', 'gV'}, 'All represented inputs/outputs/gradients')
        pinned(meta['payload'])
    return plan


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def span_elements(shape, stride):
    require(len(shape) == len(stride) and all(d > 0 for d in shape), 'Actual nonempty shape')
    active = sorted((s, d) for d, s in zip(shape, stride) if d > 1)
    extent = 1
    for s, d in active:
        require(s >= extent, 'Nonoverlapping recorded strides required; no invented broadcast reconstruction')
        extent = s * (d - 1) + extent
    return 1 + sum((d - 1) * s for d, s in zip(shape, stride))


def represented_digest(tensor, torch):
    return hashlib.sha256(tensor.detach().to('cpu').contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def restore(torch, cpu, meta, *, needs_grad=False):
    require(meta['dtype'] == 'torch.bfloat16' and list(cpu.shape) == meta['shape']
            and cpu.dtype == torch.bfloat16 and represented_digest(cpu, torch) == meta['represented_sha256'],
            'Exact captured represented BF16 values')
    require(span_elements(meta['shape'], meta['stride']) * 2 <= 256 * 2**20, 'Bounded source-faithful stride storage')
    value = torch.empty_strided(meta['shape'], meta['stride'], dtype=torch.bfloat16, device='cuda:0')
    value.copy_(cpu)
    require(list(value.stride()) == meta['stride'] and represented_digest(value, torch) == meta['represented_sha256'],
            'Actual restored represented values/strides')
    return value.requires_grad_(needs_grad)


def implementation(torch, backend, fixture, meta):
    q, k, v = [restore(torch, fixture[n], meta['tensors'][n], needs_grad=True) for n in ('Q', 'K', 'V')]
    incoming = restore(torch, fixture['gO'], meta['tensors']['gO'])
    module = SimpleNamespace(is_causal=meta['module_is_causal'], sliding_window=meta['window'],
                             num_key_value_groups=meta['groups'])
    mask = backend.TrainingMask(meta['mask_length'], meta['mask_window'])
    torch.cuda.synchronize()
    began = time.monotonic()
    with torch.autograd.graph.save_on_cpu(pin_memory=False):
        output = backend.tiled_attention_forward(module, q, k, v, mask, **meta['caller_scalars'])[0]
    gradients = torch.autograd.grad(output, (q, k, v), incoming)
    torch.cuda.synchronize()
    seconds = time.monotonic() - began
    result = {name: t.detach() for name, t in zip(('Y', 'gQ', 'gK', 'gV'), (output, *gradients))}
    require(all(bool(torch.isfinite(t).all()) for t in result.values()), 'Finite complete operation outputs')
    return result, seconds


def independent_FP32(torch, fixture, meta):
    """One full query head at a time; explicit FP32 matmuls and analytic gradients."""
    q, k, v = [fixture[n].to('cuda:0', dtype=torch.float32) for n in ('Q', 'K', 'V')]
    incoming = fixture['gO'].to('cuda:0', dtype=torch.float32)
    B, H, T, D = q.shape
    require(B == 1 and H == 32 and T == 1924, 'Representative source geometry')
    output = torch.empty((B, T, H, D), dtype=torch.float32, device='cuda:0')
    gq, gk, gv = torch.empty_like(q), torch.zeros_like(k), torch.zeros_like(v)
    positions = torch.arange(T, device='cuda:0')
    allowed = positions[None, :] <= positions[:, None]
    if meta['window'] is not None:
        allowed &= positions[None, :] > positions[:, None] - meta['window']
    groups = H // k.shape[1]
    for head in reversed(range(H)):
        kv = head // groups
        scores = q[0, head].matmul(k[0, kv].T) * meta['scaling']
        scores.masked_fill_(~allowed, -math.inf)
        probability = scores.softmax(dim=-1)
        output[0, :, head] = probability.matmul(v[0, kv])
        go = incoming[0, :, head]
        dp = go.matmul(v[0, kv].T)
        ds = probability * (dp - (dp * probability).sum(dim=-1, keepdim=True))
        gq[0, head] = ds.matmul(k[0, kv]) * meta['scaling']
        gk[0, kv].add_(ds.T.matmul(q[0, head]) * meta['scaling'])
        gv[0, kv].add_(probability.T.matmul(go))
        del scores, probability, go, dp, ds
    return {'Y': output, 'gQ': gq, 'gK': gk, 'gV': gv}


def errors(torch, value, reference, *, paired):
    x, r = value.float(), reference.float()
    require(x.shape == r.shape and bool(torch.isfinite(x).all()) and bool(torch.isfinite(r).all()), 'Finite same-shape metrics')
    diff = (x - r).abs()
    rms = r.square().mean().sqrt()
    tiny = torch.finfo(torch.float32).tiny
    relative = float((x - r).norm() / r.norm().clamp_min(tiny))
    if paired:
        limit = 1e-6 * (rms + r.abs())
    else:
        # Exact normal BF16 ULP from exponent, without new contraction precision.
        magnitude = r.to(torch.bfloat16).float().abs()
        _, exponent = torch.frexp(magnitude)
        ulp_exponent = torch.where(magnitude == 0, torch.full_like(exponent, -133),
                                   (exponent - 8).clamp_min(-133))
        ulp = torch.ldexp(torch.ones_like(r), ulp_exponent)
        limit = 2 * ulp + 32 * torch.finfo(torch.float32).eps * rms
    bad = diff > limit
    rr, xx = r.reshape(-1, r.shape[-1]), x.reshape(-1, x.shape[-1])
    zero_rows = (rr == 0).all(-1)
    zero_fail = zero_rows & (xx != 0).any(-1)
    row_relative = (xx - rr).norm(dim=-1) / rr.norm(dim=-1).clamp_min(tiny)
    row_bad = row_relative > (1e-6 if paired else 0.01)
    indices = torch.nonzero(bad, as_tuple=False)[:32].to('cpu').tolist()
    passed = relative <= (1e-6 if paired else 0.005) and not bool(bad.any()) and not bool(zero_fail.any())
    if not paired:
        passed = passed and not bool(row_bad.any())
    return dict(relative_L2=relative, max_abs=float(diff.max()), coordinate_failures=int(bad.sum()),
                row_failures=int(row_bad.sum()), exact_zero_rows=int(zero_rows.sum()),
                exact_zero_row_failures=int(zero_fail.sum()), first32_coordinate_outliers=indices,
                finite=True, passed=passed, scope='FP32 metrics; exact hashes remain diagnostics')


def run(plan_path, output):
    began = time.monotonic()
    done = threading.Event()
    threading.Thread(target=lambda: (done.wait(180) or os._exit(124)), daemon=True).start()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Whole operation180s')))
    signal.alarm(180)
    report = dict(status='FAILED_BEFORE_NUMERICAL_QUALIFICATION', numerical_qualified=False,
                  training_quality_qualified=False, performance_promotion=False, whole_started_monotonic=began)
    torch = None
    try:
        plan = admission(plan_path)
        from e2b_actor_density_v1 import inherited_leases
        leases = inherited_leases((1,))
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == plan['GPU']['UUID'], 'One root-leased original rank1 card')
        import torch
        import pynvml
        from safetensors.torch import load_file, save_file
        require(torch.version.git_version == plan['Torch_git'], 'Pinned Torch build')
        torch.set_num_threads(1)
        props = torch.cuda.get_device_properties(0)
        require(str(props.uuid).lower().removeprefix('gpu-') == plan['GPU']['UUID'].lower().removeprefix('gpu-')
                and [props.major, props.minor] == [12, 0], 'Actual original fixture hardware UUID/capability')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByUUID(plan['GPU']['UUID'])
        board_initial = pynvml.nvmlDeviceGetMemoryInfo(handle).used
        initial = torch.cuda.memory_allocated()
        def guard():
            while not done.wait(0.05):
                rss = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
                if (rss > 4 * 2**30 or torch.cuda.memory_allocated() > 3 * 2**30
                        or pynvml.nvmlDeviceGetMemoryInfo(handle).used - board_initial > 4 * 2**30):
                    os._exit(125)
        threading.Thread(target=guard, daemon=True).start()
        output.mkdir(exist_ok=False)
        sys_path = str(ROOT / 'grpo_workstation_lab/adapters')
        import sys
        sys.path.insert(0, sys_path)
        import gemma_tiled_efficient_training_v8 as native
        candidate = load(plan['candidate_source']['path'], 'held_native_v8_GPU_accumulation')
        results = []
        for kind, item in plan['capture_join']['metadata'].items():
            meta = json.loads(Path(item['path']).read_text())
            fixture = load_file(meta['payload']['path'], device='cpu')
            native1, nt1 = implementation(torch, native, fixture, meta)
            native2, nt2 = implementation(torch, native, fixture, meta)
            candidate1, ct1 = implementation(torch, candidate, fixture, meta)
            candidate2, ct2 = implementation(torch, candidate, fixture, meta)
            reference = independent_FP32(torch, fixture, meta)
            metrics = {}
            for name in ('Y', 'gQ', 'gK', 'gV'):
                metrics[name] = dict(native_repeat=errors(torch, native2[name], native1[name], paired=True),
                    candidate_repeat=errors(torch, candidate2[name], candidate1[name], paired=True),
                    paired=errors(torch, candidate1[name], native1[name], paired=True),
                    native_reference=errors(torch, native1[name], reference[name], paired=False),
                    candidate_reference=errors(torch, candidate1[name], reference[name], paired=False),
                    capture_native=errors(torch, native1[name], fixture[name].to('cuda:0'), paired=True),
                    native_SHA256=represented_digest(native1[name], torch),
                    candidate_SHA256=represented_digest(candidate1[name], torch))
            path = output / (kind + '-FP32-reference.safetensors')
            save_file({name: tensor.to('cpu').contiguous() for name, tensor in reference.items()}, str(path))
            require(sum(p.stat().st_size for p in output.iterdir()) <= 512 * 2**20, 'Bounded reusable FP32 reference artifacts')
            results.append(dict(kind=kind, metrics=metrics,
                passed=all(item['passed'] for m in metrics.values() for key, item in m.items() if isinstance(item, dict)),
                native_host_forward_backward_seconds=[nt1, nt2], candidate_host_forward_backward_seconds=[ct1, ct2],
                timing_scope='Diagnostic host synchronized forward/backward, original save_on_cpu included; input restore excluded. '
                             'No ABBA/performance qualification or complete training claim.',
                reference=dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path))))
            del fixture, native1, native2, candidate1, candidate2, reference, metrics
            gc.collect()
            torch.cuda.synchronize()
        report.update(cases=results, numerical_qualified=all(x['passed'] for x in results),
                      initial_allocator_bytes=initial, observed_lease_FDs=leases,
                      peak_allocator_bytes=torch.cuda.max_memory_allocated(),
                      FP32_reference_scope='Independent FP32 audited only; no FP64 or absolute-exact oracle claim')
        require(report['numerical_qualified'], 'Predeclared paired/FP32 absolute/repeat/zero-row numerical gate')
        report['status'] = 'OPERATION_NUMERICAL_SCREEN_PASS_QUALITY_TRAINING_HELD'
    except BaseException as error:
        report['error'] = type(error).__name__ + ': ' + str(error)
        raise
    finally:
        if torch is not None and torch.cuda.is_initialized():
            gc.collect()
            torch.cuda.synchronize()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            report['final_allocator_bytes'] = torch.cuda.memory_allocated()
            report['owned_allocator_cleanup_pass'] = report['final_allocator_bytes'] == report.get('initial_allocator_bytes', 0)
            if not report['owned_allocator_cleanup_pass']:
                report['numerical_gate_before_cleanup'] = report['numerical_qualified']
                report['numerical_qualified'] = False
                report['status'] = 'FAILED_OWNED_ALLOCATOR_CLEANUP'
        report['whole_worker_seconds'] = time.monotonic() - began
        output.mkdir(exist_ok=True)
        (output / 'operation.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        done.set()
        signal.alarm(0)
    require(report.get('owned_allocator_cleanup_pass'), 'Strict final owned allocator lifecycle')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_GPU_calls":0}')
    else:
        require(args.plan == AP and args.output is not None, 'Exact held numerical operation')
        run(args.plan, args.output)
