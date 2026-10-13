"""Default-off actual-shape packed/r32 TP4 projection screen; no model binding."""
import argparse
import datetime
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import time
import traceback

ORIGINAL_SHA = 'cc11e28bd751adc8813732567bef29a8cda6cf745ca3fcee68a23a07ce956c8d'
DISTRIBUTED_SHA = '0f21dbcb5474d6b0a2e63f790e418b5936ecbe04be33116c082bee8d0ae3a4b8'
DIRECT_GUARD_SHA = 'f22f7abfc1a66a6df6b2b124dac473f74b19fb85e817dba0ae1deb89b0c8a159'
BASIS_SHA = '469ada53a3ecce70603762565e6b20b0258d3994e2c589bbdfce26bdbac4cc3f'
PHYSICAL = [2, 3, 4, 5]
UUIDS = ['GPU-ef79a5da-b848-4f9d-0757-fef2c475b445', 'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7',
         'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c', 'GPU-1738707b-dfa6-96df-839a-a291d4272011']
PROJECTIONS = [('column', 21504, 5376), ('row', 5376, 21504)]
TOLS = {'native': {'Y': .005, 'dX': .01, 'dA': .01, 'dB': .01},
        'column': {'Y': .005, 'dX': .01, 'dA': .01, 'dB': .01},
        'row': {'Y': .02, 'dX': .02, 'dA': .02, 'dB': .02}}
PRODUCER = 1
TORCH_CAP = 14 * 2**30  # Reserve up to 2 GiB for driver/NCCL under the 16 GiB queue cap.


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, expected):
    assert sha(path) == expected
    spec = importlib.util.spec_from_file_location('_projection_' + Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def memory_contract(M, O, I, style):
    assert (style, O, I) in PROJECTIONS and M in (17, 8192, 62976)
    return dict(M=M, O=O, I=I, rank=32, scale=2,
                full_BF16_X_bytes=2*M*I, full_BF16_G_bytes=2*M*O,
                full_BF16_output_bytes=2*M*O, full_FP32_LoRA_output_bytes=4*M*O,
                local_BF16_X_bytes=2*M*(I if style == 'column' else I//4),
                local_BF16_Y_bytes=2*M*(O//4 if style == 'column' else O),
                full_packed_and_scales_bytes=O*I//2 + 2*O*(I//32),
                required_activation_SUM_payload_bytes=2*M*(I if style == 'column' else O),
                required_FP32_LoRA_SUM_payload_bytes=4*32*(I if style == 'column' else O),
                scope='Tensor sizes and collective payloads, not allocator peak or PCIe wire bytes.')


def screen(torch, value, ref, absolute, relative_limit, reduction_terms):
    error = (value.float()-ref).abs()
    rms = ref.square().mean().sqrt()
    relative = torch.linalg.vector_norm(error)/torch.linalg.vector_norm(ref).clamp_min(1e-30)
    gamma = reduction_terms*2**-24/(1-reduction_terms*2**-24)
    ulp = torch.pow(2., torch.floor(torch.log2(ref.abs().clamp_min(2**-126)))-7)
    bound = (8*2**-8 + 2*gamma)*absolute + 64*2**-24*rms + 2*ulp
    ratio = error/bound.clamp_min(1e-30)
    index = int(ratio.flatten().argmax().item())
    result = dict(finite=bool(torch.isfinite(value).all().item()), relative_L2=float(relative.item()),
                  limit=relative_limit, coordinate_outliers=int((error > bound).sum().item()),
                  max_normalized_error=float(ratio.max().item()), worst_flat_index=index,
                  worst_error=float(error.flatten()[index].item()), worst_bound=float(bound.flatten()[index].item()),
                  FP32_reduction_terms=reduction_terms)
    result['passed'] = result['finite'] and result['relative_L2'] <= relative_limit and result['coordinate_outliers'] == 0
    return result


def shared_tensor(torch, dist, rank, shape, dtype, generator, kind='normal'):
    device = torch.device('cuda', rank)
    if rank != PRODUCER:
        value = torch.empty(shape, dtype=dtype, device=device)
    elif kind == 'words':
        value = torch.randint(-(2**31), 2**31-1, shape, dtype=dtype, device=device, generator=generator)
    elif kind == 'scales':
        value = (torch.randint(1, 128, shape, device=device, generator=generator).float()/1024).to(dtype)
    else:
        value = (torch.randn(shape, device=device, generator=generator)/8).to(dtype)
    dist.broadcast(value, src=PRODUCER)
    return value


def projection_modules(torch, native, kernel, original, dist, rank, generator, style, O, I):
    packed = shared_tensor(torch, dist, rank, (O, I//8), torch.int32, generator, 'words')
    scales = shared_tensor(torch, dist, rank, (O, I//32), torch.bfloat16, generator, 'scales')
    A = shared_tensor(torch, dist, rank, (32, I), torch.float32, generator)
    B = shared_tensor(torch, dist, rank, (O, 32), torch.float32, generator)
    full = original.module_from_view(torch, native, packed, scales, O, I)
    lo, hi = original.boundaries(O, I, style)[rank]
    p, s = (packed[lo:hi], scales[lo:hi]) if style == 'column' else (packed[:, lo//8:hi//8], scales[:, lo//32:hi//32])
    local = original.module_from_view(torch, native, p, s, O//4 if style == 'column' else O, I if style == 'column' else I//4)
    W = full.dequantize_weight()
    representations = []
    for name, module, expected in [('native', full, W), (style, local, W[lo:hi] if style == 'column' else W[:, lo:hi])]:
        assert torch.equal(module.dequantize_weight(), expected)
        module.weight_packed = torch.nn.Parameter(module.weight_packed.clone().contiguous(), requires_grad=False)
        module.__dict__.pop('_int4_quant_state', None)
        qs = module.quant_state
        assert qs._launch is None and qs._fast is None and qs.layout is None
        assert kernel.int4_repack_(module.weight_packed, qs) == 'tinygemm'
        assert torch.equal(module.dequantize_weight(), expected)
        representations.append(dict(style=name, shape=list(qs.shape), exact_BF16_decode=True, layout=qs.layout, training=qs.training))
    return full, local, W, A, B, representations


def prepare(torch, original, rank, style, X, A, B, G):
    if style == 'native':
        x, a, b, g = X, A, B, G
    else:
        lo, hi = original.boundaries(B.shape[0], A.shape[1], style)[rank]
        x, a, b, g = (X, A, B[lo:hi], G[:, lo:hi]) if style == 'column' else (X[:, lo:hi], A[:, lo:hi], B, G)
    return tuple(v.detach().contiguous().requires_grad_() for v in (x, a, b)), g.contiguous()


def timed_step(torch, dist, original, module, style, inputs, G):
    x, a, b = inputs
    start, forward_end, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    began = time.perf_counter()
    start.record()
    y = original.ordinary_peft(module, x, a, b)
    output = y
    if style == 'row':
        output = y.detach().clone()
        dist.all_reduce(output)
    forward_end.record()
    dx, da, db = torch.autograd.grad(y, (x, a, b), G)
    if style == 'column':
        dist.all_reduce(dx)
        dist.all_reduce(da)
    elif style == 'row':
        dist.all_reduce(db)
    end.record()
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-began
    record = dict(FW_CUDA_ms=start.elapsed_time(forward_end), FW_VJP_CUDA_ms=start.elapsed_time(end),
                  FW_VJP_host_ms=elapsed*1000, resident_before_bytes=resident,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
    # One untimed finite screen per sample; reductions operate entirely on GPU tensors.
    record['finite'] = all(bool(torch.isfinite(v).all().item()) for v in (output, dx, da, db))
    assert record['finite'] and record['peak_allocated_bytes'] <= TORCH_CAP
    return record


def benchmark(torch, dist, original, rank, module, style, X, A, B, G, deadline):
    record = dict(style=style, capacity_passed=False, samples=[])
    try:
        inputs, incoming = prepare(torch, original, rank, style, X, A, B, G)
        for index in range(4):
            assert time.monotonic() < deadline, 'Internal cost reserve'
            sample = timed_step(torch, dist, original, module, style, inputs, incoming)
            if index: record['samples'].append(sample)
        record['capacity_passed'] = True
    except torch.OutOfMemoryError as error:
        if style != 'native': raise
        record.update(error=str(error)[:2048], failure_class='native_full_projection_allocator_cap',
                      observed_peak_allocated_bytes=torch.cuda.max_memory_allocated(), samples=[])
    return record


def assess_ranks(ranks, boot):
    assert len(ranks) == 4
    for rank, r in enumerate(ranks):
        assert r['rank'] == rank and r['closed'] and r['passed'] and r['boot_id'] == boot
        assert r['physical_GPUs'] == PHYSICAL and r['UUIDs'] == UUIDS and r['worker_sha256'] == sha(__file__)
        assert r['actual_UUID'].removeprefix('GPU-').lower() == UUIDS[rank].removeprefix('GPU-').lower()
        assert r['SM'] == ([12, 0] if rank == 3 else [8, 9]) and r['nccl_version'] == [2, 29, 7]
        assert r['direct_before_payload']['all_rank_admitted'] and r['direct_after_payload']['all_rank_admitted']
        assert r['direct_after_destroy']['passed'] and r['direct_after_destroy']['rank'] == rank
        assert len(r['projections']) == 2
        for p, (style, O, I) in zip(r['projections'], PROJECTIONS):
            assert (p['style'], p['O'], p['I']) == (style, O, I)
            assert len(p['numeric']) == 2 and len(p['timing']) == 2
            for c, zero in zip(p['numeric'], (False, True)):
                assert c['zero_B'] is zero and c['M'] == 17
                assert set(c['results']) == {'native', style}
                for name, v in c['results'].items():
                    assert v['passed'] and math.isfinite(v['norm_relative_error']) and 0 <= v['norm_relative_error'] <= .02
                    assert v['zero_B_A_gradient_exact'] and v['B_gradient_nonzero']
                    assert set(v['metrics']) == set(TOLS[name])
                    for metric, m in v['metrics'].items():
                        assert m['passed'] and m['finite'] and m['limit'] == TOLS[name][metric]
                        assert math.isfinite(m['relative_L2']) and 0 <= m['relative_L2'] <= m['limit']
                        assert m['coordinate_outliers'] == 0 and 0 <= m['max_normalized_error'] <= 1
            for t, M in zip(p['timing'], (8192, 62976)):
                assert t['M'] == M and t['TP']['capacity_passed'] and len(t['TP']['samples']) == 3
                for sample in t['TP']['samples']:
                    assert sample['finite'] and all(math.isfinite(sample[k]) and 0 < sample[k] < 180000 for k in ('FW_CUDA_ms', 'FW_VJP_CUDA_ms', 'FW_VJP_host_ms'))
                    assert 0 < sample['peak_allocated_bytes'] <= TORCH_CAP
                if rank == PRODUCER:
                    n = t['native']
                    assert n['capacity_passed'] or (M == 62976 and n['failure_class'] == 'native_full_projection_allocator_cap')
                    if n['capacity_passed']: assert len(n['samples']) == 3
                else: assert t['native'] is None
    return True


def run(args):
    rank = int(os.environ['RANK'])
    plan = json.loads(args.plan.read_text())
    began = time.monotonic()
    assert sha(args.plan) == os.environ['BASELINE32K_FABRIC_PLAN_SHA256']
    assert plan['root_authorized_once'] and plan['source_review_passed'] and plan['dispatch_allowed']
    assert plan['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert 0 <= time.time()-plan['issued_unix'] < 120 and time.time() < plan['expires_unix'] <= plan['issued_unix']+270
    assert (plan['consumer_seconds'], plan['parent_seconds'], plan['queue_seconds']) == (180, 210, 240)
    assert plan['physical_GPUs'] == PHYSICAL and plan['GPU_UUIDs'] == UUIDS and plan['excluded_GPU'] == 6
    assert plan['synthetic_only'] and plan['manual_VJP_operation_only'] and plan['worker_sha256'] == sha(__file__)
    assert os.environ['WORLD_SIZE'] == os.environ['LOCAL_WORLD_SIZE'] == '4' and os.environ['LOCAL_RANK'] == str(rank)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ','.join(UUIDS)
    assert set(os.sched_getaffinity(0)) == set(plan['CPU_ids']) and len(plan['CPU_ids']) == 4
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    assert os.environ['NCCL_DEBUG'] == 'INFO' and os.environ['NCCL_DEBUG_SUBSYS'] == 'INIT,GRAPH,P2P'
    assert os.environ['NCCL_DEBUG_FILE'] == str(args.output/'nccl.%h.%p.log')
    original = load(args.original, ORIGINAL_SHA)
    previous = load(args.distributed, DISTRIBUTED_SHA)
    guard = load(args.direct_guard, DIRECT_GUARD_SHA)
    assert sha(args.basis) == BASIS_SHA
    basis = json.loads(args.basis.read_text())
    assert basis['passed'] and basis['consumer_closed_and_removed'] and basis['passing_numeric_sets'] == 24
    args.output.mkdir(exist_ok=True)
    target = args.output/f'rank{rank}.json'
    assert not target.exists()
    report = dict(schema=1, rank=rank, closed=False, passed=False, physical_GPUs=PHYSICAL, UUIDs=UUIDS,
                  boot_id=plan['boot_id'], projections=[], transport_qualified=None,
                  scope='Synthetic actual 31B projection shapes, native packed/r32 scale2, manual VJPs. Diagnostic timings may share the workstation; no model, optimizer, sustained MFU or quality qualification.',
                  timing_contract='One warm-up and three measured FW+manual-VJP calls. CUDA events plus wall time include required TP collectives; input preparation/broadcast and finite checks excluded. Column output and owned gradients remain sharded. Native control runs on physical GPU3 while the other ranks wait.',
                  memory_contract='Full X/G fixtures remain live on every rank for shared-input comparisons. This conservative fixture overhead is included in measured peak; native allocator-cap failure is retained, not a speedup.',
                  reference='CUDA FP32 analytic oracle with TF32 disabled; original represented BF16 X/W/G and FP32 A/B, M17 zero/nonzero B. Coordinate gamma uses max(O,I), not the old512 bound.')
    initialized = False
    try:
        import torch
        import torch.distributed as dist
        torch.set_num_threads(1)
        torch.cuda.set_device(rank)
        props = torch.cuda.get_device_properties(rank)
        assert torch.cuda.device_count() == 4 and str(props.uuid).removeprefix('GPU-').lower() == UUIDS[rank].removeprefix('GPU-').lower()
        assert (props.major, props.minor) == ((12, 0) if rank == 3 else (8, 9))
        torch.cuda.set_per_process_memory_fraction(TORCH_CAP/props.total_memory, rank)
        torch.backends.cuda.matmul.allow_tf32 = False
        os.environ['UNSLOTH_INT4_LAYOUT'] = 'tinygemm'
        report.update(actual_UUID=str(props.uuid), SM=[props.major, props.minor], torch_version=torch.__version__,
                      nccl_version=list(torch.cuda.nccl.version()), torch_allocator_cap_bytes=TORCH_CAP)
        kernel, native = original.private_native(args.native_kernel, args.native_model)
        cursor = guard.direct_log_start(rank)
        dist.init_process_group('nccl', timeout=datetime.timedelta(seconds=60))
        initialized = True
        report['direct_before_payload'] = guard.direct_route_gate(torch, dist, rank, 4, cursor)
        generator = torch.Generator(device=torch.device('cuda', rank)).manual_seed(2026101302)
        for style, O, I in PROJECTIONS:
            p = dict(style=style, O=O, I=I, numeric=[], timing=[])
            report['projections'].append(p)
            full, local, W, A, B, p['representations'] = projection_modules(torch, native, kernel, original, dist, rank, generator, style, O, I)
            X = shared_tensor(torch, dist, rank, (17, I), torch.bfloat16, generator)
            G = shared_tensor(torch, dist, rank, (17, O), torch.bfloat16, generator)
            for zero in (False, True):
                b = torch.zeros_like(B) if zero else B
                reference, absolute = original.scalar_reference(torch, X, W, A, b, G)
                results = {}
                for name in ('native', style):
                    if name == 'native':
                        values = original.evaluate(torch, [full], 'native', X, A, b, G)
                        norm = (values['dA'].square().sum()+values['dB'].square().sum()).sqrt()
                    else:
                        values, norm = previous.distributed_vjp(torch, dist, original, local, style, rank, X, A, b, G, [])
                    metrics = {key: screen(torch, values[key], reference[key], absolute[key], TOLS[name][key], max(O, I)) for key in TOLS[name]}
                    refnorm = (reference['dA'].square().sum()+reference['dB'].square().sum()).sqrt()
                    norm_error = float(((norm-refnorm).abs()/refnorm.clamp_min(1e-30)).item())
                    exact = not zero or bool((values['dA'] == 0).all().item())
                    nonzero = bool((values['dB'] != 0).any().item())
                    results[name] = dict(metrics=metrics, norm_relative_error=norm_error, zero_B_A_gradient_exact=exact,
                                         B_gradient_nonzero=nonzero, passed=all(m['passed'] for m in metrics.values()) and norm_error <= .02 and exact and nonzero)
                    del values
                p['numeric'].append(dict(M=17, zero_B=zero, results=results))
                del reference, absolute
            status = torch.tensor([int(all(v['passed'] for c in p['numeric'] for v in c['results'].values()))], device=rank, dtype=torch.int32)
            dist.all_reduce(status, op=dist.ReduceOp.MIN)
            assert int(status.item()) == 1, 'Actual-shape numerical gate failed; stop before timing'
            del W, X, G, b, norm, refnorm, status
            gc.collect()
            torch.cuda.empty_cache()
            for M in (8192, 62976):
                assert time.monotonic()-began < 150, 'Internal cost reserve before full allocation'
                X = shared_tensor(torch, dist, rank, (M, I), torch.bfloat16, generator)
                G = shared_tensor(torch, dist, rank, (M, O), torch.bfloat16, generator)
                dist.barrier()
                n = benchmark(torch, dist, original, rank, full, 'native', X, A, B, G, began+165) if rank == PRODUCER else None
                gc.collect()
                torch.cuda.empty_cache()
                dist.barrier()
                t = benchmark(torch, dist, original, rank, local, style, X, A, B, G, began+165)
                p['timing'].append(dict(M=M, memory=memory_contract(M, O, I, style), native=n, TP=t))
                del X, G
                gc.collect()
                torch.cuda.empty_cache()
            assert all(v.grad is None for module in (full, local) for v in module.parameters())
            del full, local, A, B
            gc.collect()
            torch.cuda.empty_cache()
        report['direct_after_payload'] = guard.direct_route_gate(torch, dist, rank, 4, cursor)
        report['passed'] = True
    except BaseException as error:
        report.update(error=type(error).__name__+': '+str(error)[:4096], traceback=traceback.format_exc()[-8192:])
    finally:
        if initialized:
            try:
                dist.destroy_process_group()
                report['direct_after_destroy'] = guard.read_direct_segment(cursor)
            except BaseException as error:
                report.update(passed=False, cleanup_error=str(error)[:2048])
        report.update(closed=True, seconds=time.monotonic()-began, worker_sha256=sha(__file__))
        raw = json.dumps(report, indent=2)+'\n'
        assert len(raw.encode()) < 2**20
        target.write_text(raw)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    for field in ('plan', 'output', 'original', 'distributed', 'native-kernel', 'native-model', 'basis', 'direct-guard'):
        parser.add_argument('--'+field, type=Path)
    args = parser.parse_args()
    if args.run:
        assert all(getattr(args, field.replace('-', '_')) for field in ('plan', 'output', 'original', 'distributed', 'native-kernel', 'native-model', 'basis', 'direct-guard'))
        raise SystemExit(run(args))
    print('{"default_off":true,"framework_GPU_Docker_queue_calls":0}')
