"""Default-off packed/r32 GELU-tanh MLP: numerical chain rule and sharded timing."""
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

SHAPE_HELPER_SHA = '9f247c0d42721911a79220630459b26802d875d29e725aa43904a92a09d356f2'
ORIGINAL_SHA = 'cc11e28bd751adc8813732567bef29a8cda6cf745ca3fcee68a23a07ce956c8d'
DIRECT_GUARD_SHA = 'f22f7abfc1a66a6df6b2b124dac473f74b19fb85e817dba0ae1deb89b0c8a159'
BASIS_SHA = '325648780bfbba69d534438046c80f3d4c737f9ea4d5fb7239fca1c8207857e9'
CONFIG_SHA = 'b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2'
MODEL_SHA = '64ecac478c7d11b9a6993ea194bdf98ce867d0e6d361295d976140e0ded53933'
ACTIVATION_SHA = '4b1a469c24be4e4c6320536ad55a7337d24de04c3ecc71597fbf0267f1560612'
PHYSICAL = [2, 3, 4, 5]
UUIDS = ['GPU-ef79a5da-b848-4f9d-0757-fef2c475b445', 'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7',
         'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c', 'GPU-1738707b-dfa6-96df-839a-a291d4272011']
PARAMS = ('Ag', 'Bg', 'Au', 'Bu', 'Ad', 'Bd')
REPLICATED = ('Ag', 'Au', 'Bd')
OWNED = ('Bg', 'Bu', 'Ad')
TORCH_CAP = 14*2**30
LIMITS = {'Y': .02, 'dX': .025, **{'d'+name: .025 for name in PARAMS}}
MAX_ERROR_RMS = .25


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, digest):
    assert sha(path) == digest
    spec = importlib.util.spec_from_file_location('_mlp_'+Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config_gate(path, site):
    assert sha(path) == CONFIG_SHA
    config = json.loads(path.read_text())['text_config']
    assert (config['hidden_size'], config['intermediate_size'], config['hidden_activation'],
            config['num_kv_shared_layers'], config['use_double_wide_mlp']) == (5376, 21504, 'gelu_pytorch_tanh', 0, False)
    assert sha(site/'transformers/models/gemma4/modeling_gemma4.py') == MODEL_SHA
    assert sha(site/'transformers/activations.py') == ACTIVATION_SHA
    return dict(activation='gelu_pytorch_tanh', hidden=5376, intermediate=21504,
                config_sha256=CONFIG_SHA, model_source_sha256=MODEL_SHA, activation_source_sha256=ACTIVATION_SHA)


def analytic_reference(torch, X, W, parameters, G):
    """Independent FP32 chain rule; explicit tanh-GELU derivative, no autograd."""
    x, incoming = X.float(), G.float()
    weights = {key: value.float() for key, value in W.items()}
    def forward(value, name):
        a, b = parameters['A'+name], parameters['B'+name]
        return value@weights[name].t() + 2*(value@a.t())@b.t()
    def vjp(value, name, gradient):
        a, b = parameters['A'+name], parameters['B'+name]
        gb = gradient@b
        return (gradient@weights[name]+2*gb@a,
                2*gb.t()@value, 2*gradient.t()@(value@a.t()))
    gate, up = forward(x, 'g'), forward(x, 'u')
    t = torch.tanh(math.sqrt(2/math.pi)*(gate+.044715*gate.pow(3)))
    activated = .5*gate*(1+t)
    derivative = .5*(1+t) + .5*gate*(1-t.square())*math.sqrt(2/math.pi)*(1+3*.044715*gate.square())
    z = activated*up
    y = forward(z, 'd')
    dz, dad, dbd = vjp(z, 'd', incoming)
    dxg, dag, dbg = vjp(x, 'g', dz*up*derivative)
    dxu, dau, dbu = vjp(x, 'u', dz*activated)
    return dict(Y=y, dX=dxg+dxu, dAg=dag, dBg=dbg, dAu=dau, dBu=dbu, dAd=dad, dBd=dbd)


def metric(torch, value, reference, limit):
    error = (value.float()-reference).abs()
    rms = reference.square().mean().sqrt()
    norm = torch.linalg.vector_norm(reference)
    relative = torch.linalg.vector_norm(error)/norm.clamp_min(1e-30)
    max_rms = error.max()/rms.clamp_min(1e-30)
    quantiles = torch.quantile(error.flatten(), torch.tensor([.5, .99, .999], device=error.device))
    worst = int(error.flatten().argmax().item())
    row = dict(finite=bool(torch.isfinite(value).all().item()), relative_L2=float(relative.item()), limit=limit,
               max_error_over_reference_RMS=float(max_rms.item()), max_error_RMS_limit=MAX_ERROR_RMS,
               absolute_error_p50_p99_p999=quantiles.tolist(), worst_flat_index=worst,
               worst_absolute_error=float(error.flatten()[worst].item()), reference_RMS=float(rms.item()))
    row['passed'] = row['finite'] and row['relative_L2'] <= limit and row['max_error_over_reference_RMS'] <= MAX_ERROR_RMS
    return row


def prepare(parameters, X, rank, style):
    assert style in ('native', 'TP') and 0 <= rank < 4
    width = parameters['Bg'].shape[0]
    assert width % 4 == 0
    lo, hi = rank*width//4, (rank+1)*width//4
    selected = {}
    for name, value in parameters.items():
        if style == 'TP' and name in ('Bg', 'Bu'): value = value[lo:hi]
        if style == 'TP' and name == 'Ad': value = value[:, lo:hi]
        selected[name] = value.detach().contiguous().requires_grad_()
    return X.detach().requires_grad_(), selected


def mlp_forward(torch, original, modules, x, parameters, phase):
    phase['stage'] = 'forward_gate'
    gate = original.ordinary_peft(modules['g'], x, parameters['Ag'], parameters['Bg'])
    phase['stage'] = 'forward_up'
    up = original.ordinary_peft(modules['u'], x, parameters['Au'], parameters['Bu'])
    phase['stage'] = 'GELU_tanh_and_product'
    intermediate = torch.nn.functional.gelu(gate, approximate='tanh')*up
    phase['stage'] = 'forward_down'
    return original.ordinary_peft(modules['d'], intermediate, parameters['Ad'], parameters['Bd'])


def step(torch, dist, original, modules, x, parameters, G, style, phase, timed=False):
    if timed and style == 'TP':
        # All prior finite checks and preparation finish before the common start.
        dist.barrier()
    torch.cuda.synchronize()
    start, forward_end, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    began = time.perf_counter()
    start.record()
    y = mlp_forward(torch, original, modules, x, parameters, phase)
    Y = y.detach()
    if style == 'TP':
        phase['stage'] = 'row_output_SUM'
        Y = Y.clone()
        dist.all_reduce(Y)
    forward_end.record()
    phase['stage'] = 'backward_all_local_MLP_branches'
    gradients = torch.autograd.grad(y, (x, *[parameters[name] for name in PARAMS]), G)
    result = dict(Y=Y, **dict(zip(('dX', *['d'+name for name in PARAMS]), gradients)))
    if style == 'TP':
        phase['stage'] = 'combined_input_adjoint_SUM'
        result['dX'] = result['dX'].contiguous()
        dist.all_reduce(result['dX'])
        phase['stage'] = 'replicated_FP32_adapter_gradient_bucket_SUM'
        bucket = torch.cat([result['d'+name].reshape(-1) for name in REPLICATED])
        assert bucket.dtype == torch.float32
        dist.all_reduce(bucket)
        offset = 0
        for name in REPLICATED:
            old = result['d'+name]
            result['d'+name] = bucket[offset:offset+old.numel()].view(old.shape)
            offset += old.numel()
    end.record()
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-began
    timing = dict(FW_CUDA_ms=start.elapsed_time(forward_end), FW_VJP_CUDA_ms=start.elapsed_time(end),
                  FW_VJP_host_ms=elapsed*1000, resident_before_bytes=before,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
    phase['stage'] = 'untimed_finite_validation'
    timing['finite'] = all(bool(torch.isfinite(value).all().item()) for value in result.values())
    assert timing['finite'] and timing['peak_allocated_bytes'] <= TORCH_CAP
    return result, timing


def numeric(torch, dist, original, modules, parameters, W, X, G, rank):
    cases = []
    for zero in (False, True):
        p = {name: torch.zeros_like(value) if zero and name.startswith('B') else value for name, value in parameters.items()}
        reference = analytic_reference(torch, X, W, p, G)
        refnorm = sum(reference['d'+name].square().sum() for name in PARAMS).sqrt()
        results = {}
        for style in ('native', 'TP'):
            x, selected = prepare(p, X, rank, style)
            values, _ = step(torch, dist, original, modules[style], x, selected, G, style, {})
            if style == 'TP':
                # Count each owned gradient, and one copy of replicated gradients.
                norm2 = sum(values['d'+name].square().sum() for name in OWNED)
                if rank == 0: norm2 += sum(values['d'+name].square().sum() for name in REPLICATED)
                dist.all_reduce(norm2)
                for name in OWNED:
                    value = values['d'+name].contiguous()
                    pieces = [torch.empty_like(value) for _ in range(4)]
                    dist.all_gather(pieces, value)
                    values['d'+name] = torch.cat(pieces, dim=1 if name == 'Ad' else 0)
            else:
                norm2 = sum(values['d'+name].square().sum() for name in PARAMS)
            metrics = {key: metric(torch, values[key], reference[key], limit) for key, limit in LIMITS.items()}
            norm_error = float(((norm2.sqrt()-refnorm).abs()/refnorm.clamp_min(1e-30)).item())
            exact_zero = not zero or all(bool((values['d'+name] == 0).all().item()) for name in ('Ag', 'Au', 'Ad'))
            nonzero = all(bool((values['d'+name] != 0).any().item()) for name in ('Bg', 'Bu', 'Bd'))
            results[style] = dict(metrics=metrics, norm_relative_error=norm_error, zero_B_A_gradients_exact=exact_zero,
                                  B_gradients_nonzero=nonzero, passed=all(v['passed'] for v in metrics.values()) and norm_error <= .025 and exact_zero and nonzero)
            del values, x, selected
        cases.append(dict(M=17, zero_B=zero, results=results))
        del reference
    return cases


def benchmark(torch, dist, original, modules, parameters, X, G, rank, style, deadline):
    phase = dict(stage='prepare_inputs')
    result = dict(style=style, capacity_passed=False, samples=[])
    try:
        x, selected = prepare(parameters, X, rank, style)
        for index in range(4):
            assert time.monotonic() < deadline, 'Internal cost reserve'
            values, timing = step(torch, dist, original, modules, x, selected, G, style, phase, timed=True)
            if index: result['samples'].append(timing)
            del values
        result['capacity_passed'] = True
    except torch.OutOfMemoryError as error:
        if style == 'TP': raise
        result.update(error=str(error)[:2048], failure_class='native_MLP_allocator_cap', failure_phase=phase['stage'],
                      observed_peak_allocated_bytes=torch.cuda.max_memory_allocated(), samples=[])
    return result


def assess_ranks(ranks, boot):
    assert len(ranks) == 4
    for rank, r in enumerate(ranks):
        assert r['rank'] == rank and r['closed'] and r['passed'] and r['boot_id'] == boot
        assert r['physical_GPUs'] == PHYSICAL and r['UUIDs'] == UUIDS and r['worker_sha256'] == sha(__file__)
        assert r['actual_UUID'].removeprefix('GPU-').lower() == UUIDS[rank].removeprefix('GPU-').lower()
        assert r['SM'] == ([12, 0] if rank == 3 else [8, 9]) and r['nccl_version'] == [2, 29, 7]
        assert r['direct_before_payload']['all_rank_admitted'] and r['direct_after_payload']['all_rank_admitted']
        assert r['direct_after_destroy']['passed'] and r['direct_after_destroy']['rank'] == rank
        assert r['activation_contract']['config_sha256'] == CONFIG_SHA and len(r['numeric']) == len(r['timing']) == 2
        for case, zero in zip(r['numeric'], (False, True)):
            assert case['M'] == 17 and case['zero_B'] is zero and set(case['results']) == {'native', 'TP'}
            for v in case['results'].values():
                assert v['passed'] and math.isfinite(v['norm_relative_error']) and 0 <= v['norm_relative_error'] <= .025
                assert v['zero_B_A_gradients_exact'] and v['B_gradients_nonzero'] and set(v['metrics']) == set(LIMITS)
                for key, m in v['metrics'].items():
                    assert m['passed'] and m['finite'] and m['limit'] == LIMITS[key] and 0 <= m['relative_L2'] <= LIMITS[key]
                    assert m['max_error_RMS_limit'] == MAX_ERROR_RMS and 0 <= m['max_error_over_reference_RMS'] <= MAX_ERROR_RMS
        for t, M in zip(r['timing'], (8192, 62976)):
            assert t['M'] == M and t['TP']['capacity_passed'] and len(t['TP']['samples']) == 3
            for sample in t['TP']['samples']:
                assert sample['finite'] and 0 < sample['peak_allocated_bytes'] <= TORCH_CAP
                assert all(math.isfinite(sample[k]) and 0 < sample[k] < 180000 for k in ('FW_CUDA_ms', 'FW_VJP_CUDA_ms', 'FW_VJP_host_ms'))
            if rank == 1:
                native = t['native']
                assert native['capacity_passed'] or (M == 62976 and native['failure_class'] == 'native_MLP_allocator_cap' and native['failure_phase'])
            else: assert t['native'] is None
    return True


def run(args):
    began = time.monotonic()
    rank = int(os.environ['RANK'])
    plan = json.loads(args.plan.read_text())
    assert sha(args.plan) == os.environ['BASELINE32K_FABRIC_PLAN_SHA256']
    assert plan['root_authorized_once'] and plan['source_review_passed'] and plan['dispatch_allowed']
    assert plan['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert 0 <= time.time()-plan['issued_unix'] < 120 and time.time() < plan['expires_unix'] <= plan['issued_unix']+270
    assert (plan['consumer_seconds'], plan['parent_seconds'], plan['queue_seconds']) == (180, 210, 240)
    assert plan['physical_GPUs'] == PHYSICAL and plan['GPU_UUIDs'] == UUIDS and plan['excluded_GPU'] == 6
    assert plan['worker_sha256'] == sha(__file__) and plan['synthetic_only'] and plan['manual_VJP_operation_only']
    assert os.environ['WORLD_SIZE'] == os.environ['LOCAL_WORLD_SIZE'] == '4' and os.environ['LOCAL_RANK'] == str(rank)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ','.join(UUIDS) and set(os.sched_getaffinity(0)) == set(plan['CPU_ids']) and len(plan['CPU_ids']) == 4
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    assert os.environ['NCCL_DEBUG'] == 'INFO' and os.environ['NCCL_DEBUG_SUBSYS'] == 'INIT,GRAPH,P2P'
    assert os.environ['NCCL_DEBUG_FILE'] == str(args.output/'nccl.%h.%p.log')
    original = load(args.original, ORIGINAL_SHA)
    helper = load(args.shape_helper, SHAPE_HELPER_SHA)
    guard = load(args.direct_guard, DIRECT_GUARD_SHA)
    assert sha(args.basis) == BASIS_SHA
    basis = json.loads(args.basis.read_text())
    assert basis['passed'] and basis['consumer_closed_and_removed'] and basis['passing_numeric_sets'] == 32
    activation = config_gate(args.model_config, Path('/env/venv/lib/python3.12/site-packages'))
    args.output.mkdir(exist_ok=True)
    target = args.output/f'rank{rank}.json'
    assert not target.exists()
    report = dict(schema=1, rank=rank, closed=False, passed=False, physical_GPUs=PHYSICAL, UUIDs=UUIDS, boot_id=plan['boot_id'],
                  activation_contract=activation, numeric=[], timing=[], representation=[], transport_qualified=None,
                  scope='Operation-only synthetic actual5376/21504 native INT4+r32 GELU-tanh MLP. Manual collective adjoints; no complete model/optimizer/quality/MFU qualification.',
                  comparison='One warm-up plus three diagnostic samples. Common TP sample-start barrier after prior finite validation, outside all timers. Native control computes on physicalGPU3. Whole-job startup and synthetic fixture broadcasts excluded.',
                  reference='Independent CUDA FP32 linear/MLP chain rule with explicit tanh-GELU derivative; represented BF16 weights/X/G and unchanged FP32 adapters, TF32 off. Full-M outputs finite-screened only.',
                  limits=LIMITS, max_error_RMS_limit=MAX_ERROR_RMS)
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
        report.update(actual_UUID=str(props.uuid), SM=[props.major, props.minor], torch_version=torch.__version__, nccl_version=list(torch.cuda.nccl.version()))
        kernel, native = original.private_native(args.native_kernel, args.native_model)
        cursor = guard.direct_log_start(rank)
        dist.init_process_group('nccl', timeout=datetime.timedelta(seconds=60))
        initialized = True
        report['direct_before_payload'] = guard.direct_route_gate(torch, dist, rank, 4, cursor)
        generator = torch.Generator(device=torch.device('cuda', rank)).manual_seed(2026101303)
        modules, weights, parameters = {'native': {}, 'TP': {}}, {}, {}
        for name, style, O, I in [('g', 'column', 21504, 5376), ('u', 'column', 21504, 5376), ('d', 'row', 5376, 21504)]:
            full, local, W, A, B, representations = helper.projection_modules(torch, native, kernel, original, dist, rank, generator, style, O, I)
            modules['native'][name], modules['TP'][name], weights[name] = full, local, W
            parameters['A'+name], parameters['B'+name] = A, B
            report['representation'].append(dict(projection=name, rows=representations))
        del full, local, W, A, B
        X = helper.shared_tensor(torch, dist, rank, (17, 5376), torch.bfloat16, generator)
        G = helper.shared_tensor(torch, dist, rank, (17, 5376), torch.bfloat16, generator)
        report['numeric'] = numeric(torch, dist, original, modules, parameters, weights, X, G, rank)
        status = torch.tensor([int(all(v['passed'] for c in report['numeric'] for v in c['results'].values()))], device=rank, dtype=torch.int32)
        dist.all_reduce(status, op=dist.ReduceOp.MIN)
        assert int(status.item()) == 1, 'Whole-MLP numerical gate failed before large allocations'
        del weights, X, G, status
        gc.collect()
        torch.cuda.empty_cache()
        for M in (8192, 62976):
            assert time.monotonic()-began < 150, 'Internal cost reserve'
            X = helper.shared_tensor(torch, dist, rank, (M, 5376), torch.bfloat16, generator)
            G = helper.shared_tensor(torch, dist, rank, (M, 5376), torch.bfloat16, generator)
            dist.barrier()
            n = benchmark(torch, dist, original, modules['native'], parameters, X, G, rank, 'native', began+165) if rank == 1 else None
            gc.collect()
            torch.cuda.empty_cache()
            dist.barrier()
            t = benchmark(torch, dist, original, modules['TP'], parameters, X, G, rank, 'TP', began+165)
            report['timing'].append(dict(M=M, native=n, TP=t))
            del X, G
            gc.collect()
            torch.cuda.empty_cache()
        assert all(v.grad is None for group in modules.values() for m in group.values() for v in m.parameters())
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
    fields = ('plan', 'output', 'original', 'shape-helper', 'native-kernel', 'native-model', 'basis', 'direct-guard', 'model-config')
    for field in fields: parser.add_argument('--'+field, type=Path)
    args = parser.parse_args()
    if args.run:
        assert all(getattr(args, field.replace('-', '_')) for field in fields)
        raise SystemExit(run(args))
    print('{"default_off":true,"framework_GPU_Docker_queue_calls":0}')
