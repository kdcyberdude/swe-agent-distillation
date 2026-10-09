"""Held native four-head internal-FP32-output/delta diagnostic; no promotion."""
import argparse
import ast
from decimal import Decimal, localcontext
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import struct
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-attention-reference-accuracy-resume-20261010-'
ROOT = HERE.parents[2]
ENTRY = Path(__file__).resolve()
PREP = HERE/(PREFIX+'internal-delta-preparation-v1.json')
AP = HERE/(PREFIX+'internal-delta-admitted-plan-v1.json')
TILES = [{'row_id': [0, 1, 989], 'heads': [0, 4], 'queries': [0, 1024], 'KV_head': 0, 'KV_stop': 1024},
         {'row_id': [0, 21, 1298], 'heads': [20, 24], 'queries': [1024, 1924], 'KV_head': 2, 'KV_stop': 1924}]
QUALIFICATION = {key: False for key in ('numerical', 'pilot', 'broader_quality', 'performance', 'hardware_limit')}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def small(ref, budget):
    path = Path(ref['path']); size = path.stat().st_size
    require(size <= 4*2**20 and budget[0]+size <= 8*2**20, 'Small source/provenance ceiling')
    data = path.read_bytes(); budget[0] += len(data)
    require(len(data) == ref['bytes'] and hashlib.sha256(data).hexdigest() == ref['sha256'], 'Fresh exact small source pin')
    return data


def load(ref, budget, name):
    data = small(ref, budget); spec = importlib.util.spec_from_file_location(name, ref['path'])
    module = importlib.util.module_from_spec(spec); exec(compile(data, ref['path'], 'exec'), module.__dict__)
    return module


def sha(path):
    require(Path(path).stat().st_size <= 4*2**20, 'Small queue/AP source only')
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def queue_contract(plan, output, job, *, actual_runtime=True):
    expected = {**plan['source_sha256'], str(PREP): sha(PREP), str(AP): sha(AP)}
    require(job['label'] == plan['job_label'] and job['source_sha256'] == expected, 'Exact MF registry; no extra transitive review pin')
    require(job['command'] == plan['held_command'] and job['kind'] == 'diagnostic' and job['gpus'] == [1] and job['cpu_threads'] == 1
            and job.get('worker_threads', 1) == 1 and job['max_ram_gib'] == 4 and job['timeout_seconds'] == 60
            and job['max_gpu_memory_mib'] == {'1': 5120} and job.get('environment', {}) == {}, 'Exact bounded diagnostic MF/command')
    expected_argv = [str(ENTRY), '--run', '--plan', str(AP), '--output', str(output)]
    expanded = [argument.replace('{output}', str(output)) for argument in job['command']]
    require(expanded == ['/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python', *expected_argv],
            'Declared MF command expands to exact protected worker/AP/output')
    if actual_runtime:
        require(sys.argv == expected_argv, 'Actual root worker argv and allocated output')


def admission(path, output, *, prepared_job=None):
    require(path == AP and output == ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/
            'sft31_current_attention_internal_FP32_delta_resume_20261010_v1'/'worker' and not output.exists(),
            'Exact fresh root-allocated output/AP')
    prep, plan = (json.loads(p.read_text()) for p in (PREP, path))
    require(set(plan) == set(prep)|{'root_source_admission'} and prep['default_off'] is True
            and prep['dispatch_allowed'] is False and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and all(plan[key] == value for key, value in prep.items() if key not in ('default_off', 'dispatch_allowed')),
            'Protected new source/geometry/reference/resource contract')
    budget = [0]
    for ref in plan['sources']:
        small(ref, budget)
    review = json.loads(small(plan['root_source_admission'], budget))
    require(review['source_review_passed'] is True and review['reviewed_worker_sha256'] == sha(ENTRY)
            and review['reviewed_preparation_sha256'] == sha(PREP) and review['cost'] == plan['cost']
            and review['full_update_and_paired_reader_closed_before_diagnostic'] is True,
            'Independent source review, explicit cost and earlier critical-path closure')
    selected = load(plan['selected_worker'], budget, 'frozen_two_row_reference_functions')
    selected_plan = json.loads(small(plan['selected_preparation'], budget))
    meta, _, provenance_bytes = selected.provenance(selected_plan); budget[0] += provenance_bytes
    require(budget[0] <= 8*2**20 and plan['tiles'] == TILES and plan['repeats'] == 2
            and plan['fixture'] == meta['payload'], 'Exact captured-native four-head call cohort')
    reference = json.loads(small(plan['selected_result'], budget))
    receipt = json.loads(small(plan['selected_receipt'], budget))
    require(receipt['exit_code'] == 0 and receipt['output'] == plan['selected_result']
            and receipt['source'] == plan['selected_worker'] and receipt['AP'] == plan['selected_AP']
            and receipt['root_admission'] == plan['selected_root_admission'] and not any(reference['qualification'].values()),
            'Closed selected-row reference, no qualification reuse')
    hardware = json.loads(small(plan['original_operation_AP'], budget))
    require(hardware['GPU'] == plan['GPU'] and hardware['Torch_git'] == plan['Torch_git'], 'Original rank1 capture operation hardware source join')
    if prepared_job is None:
        job = json.loads((output.parent/'job.json').read_text())
        queue_contract(plan, output, job)
    else:
        # Root stdlib preflight only; the CLI cannot select this branch.
        queue_contract(plan, output, prepared_job, actual_runtime=False)
    return plan, selected, meta, reference, budget


def observe_fork(function, source, observe):
    node = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == '_attend')
    body = ast.get_source_segment(source, node); old = '        pieces.append(out.to(query.dtype))'
    require(body.count(old) == 1, 'Exact internal FP32 out before public cast seam')
    replacement = '        _observe_internal_out(out)\n'+old
    private = body.replace(old, replacement); require(private.replace(replacement, old) == body, 'Whole one-seam source inverse')
    scope = dict(function.__globals__, _observe_internal_out=observe)
    exec(compile(private, function.__code__.co_filename, 'exec'), scope)
    return scope['_attend']


def flag_state(torch):
    return (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)


def restore_flags(torch, flags):
    torch.use_deterministic_algorithms(flags[0], warn_only=flags[1])
    torch.backends.cuda.matmul.allow_tf32 = flags[2]
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = flags[3]
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = flags[4]
    require(flag_state(torch) == flags, 'Flags restored')


def tensor_bytes(torch, value):
    return value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def exact_FP32_dot(selected, left, right):
    def integers(data):
        result = []
        for (bits,) in struct.iter_unpack('<I', data):
            exponent, fraction = (bits>>23)&255, bits&((1<<23)-1)
            require(exponent != 255, 'Finite internal FP32 dot operands')
            value = fraction if exponent == 0 else ((1<<23)+fraction) << (exponent-1)
            result.append(-value if bits>>31 else value)
        return result
    a, b = integers(left), integers(right)
    require(len(a) == len(b) == 512, 'Exact selected internal FP32 dot dimension')
    return selected.dyadic(sum(x*y for x, y in zip(a, b)), -298)


def run_tile(torch, native, source, selected, full, captured, tile, higher, cleanup_errors):
    hs, he = tile['heads']; start, end = tile['queries']; kv, stop = tile['KV_head'], tile['KV_stop']
    row = tile['row_id']; local_head, local_token = row[1]-hs, row[2]-start
    handles, observed = [], {}
    def observe(out):
        require(not observed and out.dtype == torch.float32 and list(out.shape) == [1, 4, end-start, 512], 'One actual internal FP32 SDPA output')
        with torch.no_grad():
            observed['FP32_out'] = out.detach()[0, local_head, local_token].cpu().clone()
            observed['out_shape_stride'] = {'shape': list(out.shape), 'stride': list(out.stride())}
        def hook(incoming):
            with torch.no_grad():
                require(incoming.dtype == torch.float32, 'Actual cast-backward incoming FP32 operand')
                delta = (incoming.float()*out.float()).sum(-1)
                observed['delta'] = delta[0, local_head, local_token].cpu().clone()
                observed['FP32_incoming'] = incoming[0, local_head, local_token].cpu().clone()
                observed['incoming_shape_stride'] = {'shape': list(incoming.shape), 'stride': list(incoming.stride())}
            return None
        handles.append(out.register_hook(hook))
    function = observe_fork(native.kernel._attend, source, observe)
    try:
        with torch.enable_grad():
            q = full['Q'][:, hs:he, start:end].detach().requires_grad_()
            k = full['K'][:, kv:kv+1, :stop].detach().float().requires_grad_()
            v = full['V'][:, kv:kv+1, :stop].detach().float().requires_grad_()
            incoming = full['gO'][:, start:end, hs:he].transpose(1, 2)
            public = function(q, k, v, start, 0, None, 1.0)
            gradients = torch.autograd.grad(public, (q, k, v), incoming)
        require('delta' in observed and len(handles) == 1 and public.dtype == torch.bfloat16
                and all(bool(torch.isfinite(value).all()) for value in gradients), 'Complete original three-input native backward and observation')
        native_row = tensor_bytes(torch, gradients[0][0, local_head, local_token])
        actual = [selected.bf16_decimal(bits) for bits in selected.bf16_bits(native_row)]
        old = [selected.bf16_decimal(bits) for bits in selected.bf16_bits(captured)]
        out_bytes = tensor_bytes(torch, observed['FP32_out']); go_bytes = tensor_bytes(torch, observed['FP32_incoming'])
        delta_bytes = tensor_bytes(torch, observed['delta']); delta = selected.fp32_decimal(delta_bytes)[0]
        expected_incoming = tensor_bytes(torch, incoming[0, local_head, local_token].float())
        require(go_bytes == expected_incoming, 'Hook incoming equals exact original represented dO after BF16-to-FP32 cast')
        u = Decimal(higher['precisions'][1]['diagnostics']['u']); exact_dot = exact_FP32_dot(selected, out_bytes, go_bytes)
        with localcontext() as context:
            context.prec = 120; difference = delta-u
            normalized = abs(difference/u) if u else None
            operand_difference, reduction_difference = exact_dot-u, delta-exact_dot
        return {'row_id': row, 'KV_head': kv, 'query_heads': [hs, he], 'query_tokens': [start, end], 'KV_tokens': [0, stop],
            'q_shape_stride_offset': {'shape': list(q.shape), 'stride': list(q.stride()), 'storage_offset': q.storage_offset()},
            'k_shape_stride_offset': {'shape': list(k.shape), 'stride': list(k.stride()), 'storage_offset': k.storage_offset()},
            'incoming_shape_stride_offset': {'shape': list(incoming.shape), 'stride': list(incoming.stride()), 'storage_offset': incoming.storage_offset()},
            'out_shape_stride': observed['out_shape_stride'], 'FP32_grad_out_shape_stride': observed['incoming_shape_stride'],
            'FP32_internal_out_sha256': hashlib.sha256(out_bytes).hexdigest(), 'FP32_internal_out_decimal': list(map(str, selected.fp32_decimal(out_bytes))),
            'FP32_incoming_sha256': hashlib.sha256(go_bytes).hexdigest(), 'FP32_incoming_decimal': list(map(str, selected.fp32_decimal(go_bytes))),
            'native_gQ_sha256': hashlib.sha256(native_row).hexdigest(), 'captured_gQ_sha256': hashlib.sha256(captured).hexdigest(),
            'exact_captured_gQ_repeat': native_row == captured, 'native_vs_captured_diagnostic': selected.compare(actual, old, 120),
            'native_vs_higher_diagnostic': selected.compare(actual, list(map(Decimal, higher['precisions'][1]['gQ_decimal'])), 120),
            'FP32_delta_source_expression': str(delta), 'existing_Decimal120_u': str(u), 'delta_minus_u': str(difference),
            'exact_internal_FP32_operand_dot': str(exact_dot), 'exact_operand_dot_minus_u': str(operand_difference),
            'replayed_FP32_reduction_minus_exact_operand_dot': str(reduction_difference),
            'relative_delta_difference': str(normalized) if normalized is not None else None,
            'delta_scope': 'Source-expression FP32 replay on actual hook operands/full tile. Native temporary/reduction/FMA order unobserved; replay alone proves no cause.',
            'internal_observer_scope': 'no_grad hook returns None; extra diagnostic reduction/copies may change scheduling; no performance claim.'}
    finally:
        original_error_active = sys.exc_info()[0] is not None
        errors = []
        for handle in handles:
            try:
                handle.remove()
            except BaseException as error:
                errors.append('hook_remove: '+type(error).__name__+': '+str(error))
        cleanup_errors.extend(errors)
        observed.clear()
        if errors and not original_error_active:
            raise RuntimeError('; '.join(errors))


def run(path, output):
    started = time.monotonic(); done = threading.Event()
    threading.Thread(target=lambda: (done.wait(45) or os._exit(124)), daemon=True).start()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Whole internal delta45s'))); signal.alarm(45)
    report = {'status': 'FAILED_INTERNAL_DELTA_DIAGNOSTIC', 'qualification': QUALIFICATION, 'cases': [], 'secondary_cleanup_errors': []}
    torch = None; flags = initial = None; primary = None; full = buffers = None
    try:
        plan, selected, meta, reference, budget = admission(path, output)
        sys.path.insert(0, str(HERE))
        from e2b_actor_density_v1 import inherited_leases
        report['observed_lease_FDs'] = inherited_leases((1,))
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == plan['GPU']['UUID'] and os.environ.get('CUBLAS_WORKSPACE_CONFIG') is None
                and all(os.environ.get(key) == '1' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')), 'Root GPU1/one-thread replay environment')
        def host_guard():
            while not done.wait(.05):
                if int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE') > 4*2**30:
                    os._exit(125)
        threading.Thread(target=host_guard, daemon=True).start()
        counter = selected.load_reader(plan['stage1_reader'], budget, 'counter_reader').Counter(283706000)
        selections = {name: (name, 0, 2*meta['tensors'][name]['shape'][1]*meta['tensors'][name]['shape'][2]*512) for name in ('Q', 'K', 'V', 'gO')}
        for index, tile in enumerate(TILES):
            _, head, token = tile['row_id']; selections[f'{index}.gQ'] = ('gQ', (head*1924+token)*1024, 1024)
        expected = {key: (value['shape'], 'BF16') for key, value in meta['tensors'].items()}
        buffers, ledger = selected.extract(plan['fixture'], expected, selections, counter,
            {key: value['represented_sha256'] for key, value in meta['tensors'].items()})
        require(counter.bytes == 283706000 and ledger['selected_numeric_bytes'] == 141854720, 'Single-pass declared fixture/read/selection scope')
        report['fixture_integrity_ledger'] = ledger
        import torch
        import pynvml
        base = load(plan['original_operation_source'], budget, 'frozen_original_stride_restore')
        torch.set_num_threads(1); require(torch.version.git_version == plan['Torch_git'], 'Pinned Torch build')
        props = torch.cuda.get_device_properties(0)
        require(str(props.uuid).lower().removeprefix('gpu-') == plan['GPU']['UUID'].lower().removeprefix('gpu-')
                and [props.major, props.minor] == [12, 0], 'Actual original rank1 capture architecture')
        flags = flag_state(torch); require(flags[:2] == (False, False), 'Fresh default reduction replay; no strict fallback')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        report.update(operation_flags=list(flag_state(torch)), captured_flag_scope=plan['captured_flag_scope'], capture_CUBLAS= 'unknown', replay_CUBLAS=None)
        initial = torch.cuda.memory_allocated(); pynvml.nvmlInit(); handle = pynvml.nvmlDeviceGetHandleByUUID(plan['GPU']['UUID']); board_initial = pynvml.nvmlDeviceGetMemoryInfo(handle).used
        def gpu_guard():
            while not done.wait(.05):
                if torch.cuda.memory_allocated() > 3*2**30 or pynvml.nvmlDeviceGetMemoryInfo(handle).used-board_initial > 4*2**30:
                    os._exit(125)
        threading.Thread(target=gpu_guard, daemon=True).start()
        full = {}
        for name in ('Q', 'K', 'V', 'gO'):
            cpu = torch.frombuffer(buffers[name], dtype=torch.bfloat16).reshape(meta['tensors'][name]['shape'])
            full[name] = base.restore(torch, cpu, meta['tensors'][name]); del cpu
        sys.path.insert(0, str(ROOT/'grpo_workstation_lab/adapters'))
        import gemma_tiled_efficient_training_v8 as native
        source = small(plan['native_v4_source'], budget).decode()
        for index, tile in enumerate(TILES):
            higher = next(row for row in reference['rows'] if row['row_id'] == tile['row_id'])
            for repeat in range(2):
                result = run_tile(torch, native, source, selected, full, buffers[f'{index}.gQ'], tile, higher, report['secondary_cleanup_errors'])
                result['repeat'] = repeat; report['cases'].append(result)
        full = buffers = None; report.update(status='INTERNAL_FP32_DELTA_DIAGNOSTIC_COMPLETE_ALL_QUALIFICATION_HELD',
            full_native_calls=4, peak_allocator_bytes=torch.cuda.max_memory_allocated(), small_source_provenance_bytes=budget[0],
            scope='Exact represented native four-head SDPA tiles, not complete outer v8 backward/model/checkpoint/offload; scheduling/gradmode/layout telemetry disclosed.')
    except BaseException as error:
        report['primary_error'] = type(error).__name__+': '+str(error)
        error.__traceback__ = error.__context__ = error.__cause__ = None; primary = error
    finally:
        if flags is not None:
            try:
                restore_flags(torch, flags); report['flags_restored'] = True
            except BaseException as error:
                report['flags_restored'] = False; report['secondary_cleanup_errors'].append('flags: '+type(error).__name__+': '+str(error))
        try:
            if torch is not None and torch.cuda.is_initialized():
                full = buffers = None; gc.collect(); torch.cuda.synchronize(); torch._C._cuda_clearCublasWorkspaces(); torch.cuda.empty_cache()
                report['final_allocator_bytes'] = torch.cuda.memory_allocated()
                report['owned_allocator_cleanup_pass'] = initial is not None and report['final_allocator_bytes'] == initial
        except BaseException as error:
            report['owned_allocator_cleanup_pass'] = False; report['secondary_cleanup_errors'].append('CUDA: '+type(error).__name__+': '+str(error))
        report['whole_worker_seconds'] = time.monotonic()-started
        try:
            output.mkdir(exist_ok=False); data = json.dumps(report, indent=2, allow_nan=False)+'\n'
            require(len(data.encode()) <= 2**20, 'Report1MiB'); (output/'internal-delta.json').write_text(data)
        except BaseException as error:
            report['secondary_cleanup_errors'].append('report: '+type(error).__name__+': '+str(error))
            try:
                print(json.dumps({'primary_error': report.get('primary_error'), 'secondary_cleanup_errors': report['secondary_cleanup_errors'], 'receipt_written': False}), file=sys.stderr)
            except BaseException:
                pass
        done.set(); signal.alarm(0)
    if primary is not None:
        raise primary from None
    require(not report['secondary_cleanup_errors'] and report.get('flags_restored') and report.get('owned_allocator_cleanup_pass'), 'Diagnostic cleanup required')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_GPU_calls":0,"payload_bytes_read":0}')
    else:
        run(args.plan, args.output)
