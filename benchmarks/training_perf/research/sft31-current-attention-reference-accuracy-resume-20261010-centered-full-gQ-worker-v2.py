"""Default-off two original four-head tiles; centered gQ evidence only."""
import argparse
import ast
from decimal import Decimal
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import threading
import time

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
PREFIX = 'sft31-current-attention-reference-accuracy-resume-20261010-centered-full-gQ-'
ENTRY = Path(__file__).resolve(); PREP = HERE/(PREFIX+'preparation-v2.json')
AP = HERE/(PREFIX+'admitted-plan-v2.json')
JOB = 'sft31_current_attention_centered_full_gQ_resume_20261010_v2'
QUALIFICATION = {key: False for key in ('numerical', 'pilot', 'broader_quality', 'performance', 'hardware_limit')}


def require(ok, message):
    if not ok: raise ValueError(message)


def inherited_admission(D, source):
    nodes = {n.name: ast.get_source_segment(source, n) for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
    replacements = [('admission', "'sft31_current_attention_internal_FP32_delta_resume_20261010_v2'", repr(JOB)),
                    ('queue_contract', "job['timeout_seconds'] == 60", "job['timeout_seconds'] == 90")]
    changed = dict(nodes)
    for name, old, new in replacements:
        require(nodes[name].count(old) == 1, 'One exact private infrastructure seam: '+name)
        changed[name] = nodes[name].replace(old, new)
        require(changed[name].replace(new, old) == nodes[name], 'Whole private infrastructure inverse: '+name)
    scope = dict(D.__dict__, ENTRY=ENTRY, PREP=PREP, AP=AP)
    exec(compile(changed['queue_contract']+'\n\n'+changed['admission'], str(ENTRY)+':private_D_admission', 'exec'), scope)
    original_queue = scope['queue_contract']
    def queue_contract(plan, output, job, *, actual_runtime=True):
        original_queue(plan, output, job, actual_runtime=actual_runtime)
        require(job.get('max_artifact_bytes') == 64*2**20, 'Exact64MiB job artifact ceiling')
    scope['queue_contract'] = queue_contract
    return scope['admission']


def admission(path, output, *, prepared_job=None):
    require(path == AP and output == ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/JOB/'worker' and not output.exists(),
            'Exact fresh protected centered full-gQ output/AP')
    prep = json.loads(PREP.read_text()); ref = prep['D_worker']; data = Path(ref['path']).read_bytes()
    require(len(data) == ref['bytes'] <= 4*2**20 and hashlib.sha256(data).hexdigest() == ref['sha256'], 'Pinned stdlib D infrastructure')
    spec = importlib.util.spec_from_file_location('frozen_D_centered_full_gQ', ref['path'])
    D = importlib.util.module_from_spec(spec); exec(compile(data, ref['path'], 'exec'), D.__dict__)
    plan, selected, meta, higher, budget = inherited_admission(D, data.decode())(path, output, prepared_job=prepared_job)
    incoming = json.loads(D.small(plan['incoming_result'], budget)); closed = json.loads(D.small(plan['incoming_closure'], budget))
    centered = json.loads(D.small(plan['centered_row_closure'], budget))
    selected_plan = json.loads(D.small(plan['selected_preparation'], budget))
    require(closed['schema'] == 'root_native_internal_FP32_delta_runtime_closure_v2'
            and closed['status'] == 'CLOSED_INTERNAL_FP32_DELTA4_ACTUAL_NATIVE_REPEATS_CAPTURED_ROWS_EXACT_ACCURACY_HELD'
            and closed['closure_passed'] is closed['actual_CUDA_fixture_eligible'] is True and all(closed['gates'].values())
            and closed['result'] == plan['incoming_result'] and not any(closed['qualification'].values())
            and incoming['full_native_calls'] == 4 and incoming['flags_restored'] and incoming['owned_allocator_cleanup_pass']
            and not incoming['secondary_cleanup_errors'] and not any(incoming['qualification'].values()), 'Actual original incoming/captured-row closure')
    require(centered['status'] == 'CLOSED_CENTERED_TWO_ROW_FP32_AND_BF16_DIAGNOSTICS_PASS_ALL_QUALIFICATION_HELD'
            and centered['closure_passed'] is True and not any(centered['qualification'].values()), 'Actual centered-row result closure')
    require(meta['groups'] == 8 and meta['window'] is None and meta['scaling'] == 1.0 and meta['dropout'] == 0.0
            and plan['reference'] == selected_plan['reference']
            and plan['cost']['fresh_payload_bytes'] == 567411672 and plan['cost']['extracted_numeric_bytes'] == 267945984
            and plan['cost']['full_native_calls_max'] == plan['cost']['full_centered_gQ_calls_max'] == 4
            and plan['cost']['whole_worker_seconds'] == 60 and plan['qualification'] == QUALIFICATION,
            'Same original global causal workload, retained reference, eight bounded calls and all held')
    return plan, D, selected, meta, higher, incoming, budget


def selections(meta):
    require(meta['tensors']['Q']['shape'] == meta['tensors']['gQ']['shape'] == [1, 32, 1924, 512]
            and meta['tensors']['K']['shape'] == meta['tensors']['V']['shape'] == [1, 4, 1924, 512]
            and meta['tensors']['gO']['shape'] == [1, 1924, 32, 512], 'Exact captured global geometry')
    ranges = {name: (name, 0, 2*__import__('math').prod(meta['tensors'][name]['shape'])) for name in ('Q', 'K', 'V', 'gO')}
    for i, (head, token) in enumerate(((1, 989), (21, 1298))):
        ranges[f'{i}.gQ'] = ('gQ', (head*1924+token)*1024, 1024)
    require(sum(x[2] for x in ranges.values()) == 141854720, 'Exact full inputs plus two captured row extents')
    return ranges


def absolute_metric(torch, base, source, value, reference, whole_rms):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'errors')
    original = ast.get_source_segment(source, node); old = 'rms = r.square().mean().sqrt()'
    require(original.count(old) == 1, 'Exact original absolute metric RMS seam')
    replacement = 'rms = _whole_reference_gQ_rms'; changed = original.replace(old, replacement)
    require(changed.replace(replacement, old) == original, 'Whole absolute metric inverse')
    scope = dict(base.__dict__, _whole_reference_gQ_rms=whole_rms)
    exec(compile(changed, str(ENTRY)+':original_absolute_metric', 'exec'), scope)
    result = scope['errors'](torch, value, reference, paired=False)
    result['scope'] = 'Original absolute/zero/.01-row/.005-L2 predicates on this tile; coordinate bound uses entire retained global FP32 gQ RMS. Independent FP32 reference uncertainty and all whole-VJP qualification held.'
    result['whole_reference_gQ_RMS'] = float(whole_rms.item())
    return result


def run_tile(torch, native, candidate, base, base_source, D, selected, full, full_reference, whole_rms, tile, captured, higher, retained):
    hs, he = tile['heads']; start, stop = tile['queries']; kv, end = tile['KV_head'], tile['KV_stop']
    head, token = tile['row_id'][1]-hs, tile['row_id'][2]-start
    q = full['Q'][:, hs:he, start:stop].detach().requires_grad_()
    k = full['K'][:, kv:kv+1, :end].detach().float().requires_grad_()
    v = full['V'][:, kv:kv+1, :end].detach().float().requires_grad_()
    incoming = full['gO'][:, start:stop, hs:he].transpose(1, 2)
    with torch.enable_grad():
        public = native.kernel._attend(q, k, v, start, 0, None, 1.0)
        gradients = torch.autograd.grad(public, (q, k, v), incoming)
    require(public.dtype == torch.bfloat16 and all(bool(torch.isfinite(x).all()) for x in (public, *gradients)), 'Finite unchanged native forward/three-input VJP')
    incoming_bits = D.tensor_bytes(torch, incoming[0, head, token].float())
    require(hashlib.sha256(incoming_bits).hexdigest() == retained['FP32_incoming_sha256'], 'Identical represented incoming FP32 dO selected row')
    native_bits = D.tensor_bytes(torch, gradients[0][0, head, token])
    require(native_bits == captured and hashlib.sha256(captured).hexdigest() == retained['captured_gQ_sha256'], 'Original full-call captured gQ identity')
    with torch.no_grad():
        centered, footprint, sums = candidate.centered_gQ(q, k, v, incoming, start, 1.0)
        emitted = centered.to(torch.bfloat16)
        require(all(bool(torch.isfinite(x).all()) for x in (centered, emitted, sums)), 'Finite full centered FP32/BF16 gQ and P sums')
        if start == 0: require(not bool(centered[:, :, 0].any()) and not bool(emitted[:, :, 0].any()), 'Exact four singleton gQ rows only')
        reference = full_reference[:, hs:he, start:stop]
        target = list(map(Decimal, higher['precisions'][1]['gQ_decimal']))
        require(len(target) == 512 and any(target), 'Unchanged nonzero retained Decimal120 selected target')
        outputs = {}
        for name, tensor in (('FP32', centered), ('BF16', emitted)):
            bits = D.tensor_bytes(torch, tensor[0, head, token])
            actual = selected.fp32_decimal(bits) if name == 'FP32' else [selected.bf16_decimal(x) for x in selected.bf16_bits(bits)]
            outputs[name] = dict(selected_Decimal120=selected.compare(actual, target, 120),
                selected_sha256=hashlib.sha256(bits).hexdigest(), full_tile_sha256=base.represented_digest(tensor, torch),
                retained_FP32_absolute=absolute_metric(torch, base, base_source, tensor, reference, whole_rms))
        return dict(row_id=tile['row_id'], original_tile=tile, native_captured_gQ_exact=True,
            incoming_FP32_sha256=hashlib.sha256(incoming_bits).hexdigest(),
            source_shapes_strides_offsets={name: dict(shape=list(x.shape), stride=list(x.stride()), storage_offset=x.storage_offset())
                for name, x in (('Q', q), ('K', k), ('V', v), ('gO', incoming))},
            original_native_same_call_sha256={name: base.represented_digest(x, torch) for name, x in zip(('Y', 'gQ', 'gK', 'gV'), (public, *gradients))},
            native_gK_gV_retained=True, centered_outputs=outputs, compiled_kernel_footprint=footprint,
            P_sum_FP32_min=float(sums.min()), P_sum_FP32_max=float(sums.max()),
            P_sum_is_not_exact_represented_sum=True, hybrid_scope='Native gK/gV plus manual-P gQ are diagnostic only; a shared forward derivative has not been established.')


def run(path, output):
    began = time.monotonic(); done = threading.Event(); torch = D = flags = initial = primary = None
    full = buffers = reference_buffers = full_reference = whole_rms = None
    threading.Thread(target=lambda: (done.wait(60) or os._exit(124)), daemon=True).start()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Whole full-gQ60s before admission/hashes/imports/compilation'))); signal.alarm(60)
    resource.setrlimit(resource.RLIMIT_FSIZE, (16*2**20, 16*2**20))
    report = dict(status='FAILED_CENTERED_FULL_gQ_SCREEN', qualification=QUALIFICATION, cases=[], secondary_cleanup_errors=[])
    try:
        plan, D, selected, meta, higher, retained, budget = admission(path, output)
        report['actual_argv'] = sys.argv
        report['source_join'] = dict(worker={'path': str(ENTRY), 'sha256': D.sha(ENTRY)}, PREP={'path': str(PREP), 'sha256': D.sha(PREP)},
            AP={'path': str(path), 'sha256': D.sha(path)}, root_source_admission=plan['root_source_admission'], candidate=plan['candidate'],
            incoming_closure=plan['incoming_closure'], centered_row_closure=plan['centered_row_closure'])
        sys.path.insert(0, str(HERE)); from e2b_actor_density_v1 import inherited_leases
        report['observed_lease_FDs'] = inherited_leases((1,))
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == plan['GPU']['UUID'] and os.environ.get('CUBLAS_WORKSPACE_CONFIG') is None
                and len(os.sched_getaffinity(0)) == 1 and all(os.environ.get(x) == '1' for x in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
                'GPU1 lease, CPU1/math1 and unchanged replay environment before framework')
        def host_guard():
            while not done.wait(.05):
                if int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE') > 4*2**30: os._exit(125)
        threading.Thread(target=host_guard, daemon=True).start()
        reader = selected.load_reader(plan['stage1_reader'], budget); counter = reader.Counter(567411672)
        buffers, fixture_ledger = selected.extract(plan['fixture'], {name: (x['shape'], 'BF16') for name, x in meta['tensors'].items()},
            selections(meta), counter, {name: x['represented_sha256'] for name, x in meta['tensors'].items()})
        selected_plan = json.loads(D.small(plan['selected_preparation'], budget))
        _, reference_gq_sha, additional = selected.provenance(selected_plan); budget[0] += additional
        reference_buffers, reference_ledger = selected.extract(plan['reference'], {name: (meta['tensors'][name]['shape'], 'F32') for name in ('Y', 'gQ', 'gK', 'gV')},
            {'gQ': ('gQ', 0, 126091264)}, counter, {'gQ': reference_gq_sha})
        require(counter.bytes == 567411672 and fixture_ledger['selected_numeric_bytes']+reference_ledger['selected_numeric_bytes'] == 267945984
                and budget[0] <= 8*2**20, 'One full fixture/reference pass; selected numeric bytes and small metadata bound')
        report['payload_integrity_ledgers'] = [fixture_ledger, reference_ledger]
        import torch
        import pynvml
        base_source = D.small(plan['original_operation_source'], budget).decode()
        base = D.load(plan['original_operation_source'], budget, 'frozen_global_original_restore_and_metrics')
        candidate = D.load(plan['candidate'], budget, 'frozen_centered_full_gQ_candidate')
        require(candidate.triton.__version__ == plan['Triton_version'], 'Pinned installed Triton version')
        torch.set_num_threads(1); require(torch.version.git_version == plan['Torch_git'], 'Pinned Torch build')
        props = torch.cuda.get_device_properties(0)
        require(str(props.uuid).lower().removeprefix('gpu-') == plan['GPU']['UUID'].lower().removeprefix('gpu-')
                and [props.major, props.minor] == [12, 0], 'Actual capture GPU1 SM120')
        flags = D.flag_state(torch); require(flags[:2] == (False, False), 'Fresh original default reduction cohort')
        report['initial_operation_flags'] = list(flags)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        report['operation_flags'] = list(D.flag_state(torch)); report['actual_GPU_UUID'] = plan['GPU']['UUID']; report['actual_capability'] = [12, 0]
        report['Torch_git'] = torch.version.git_version; report['Triton_version'] = candidate.triton.__version__
        torch.cuda.set_per_process_memory_fraction(3*2**30/props.total_memory)
        initial = torch.cuda.memory_allocated(); pynvml.nvmlInit(); handle = pynvml.nvmlDeviceGetHandleByUUID(plan['GPU']['UUID'])
        board_initial = pynvml.nvmlDeviceGetMemoryInfo(handle).used
        def gpu_guard():
            while not done.wait(.05):
                if torch.cuda.memory_allocated() > 3*2**30 or pynvml.nvmlDeviceGetMemoryInfo(handle).used-board_initial > 4*2**30: os._exit(125)
        threading.Thread(target=gpu_guard, daemon=True).start()
        full = {}
        for name in ('Q', 'K', 'V', 'gO'):
            cpu = torch.frombuffer(buffers[name], dtype=torch.bfloat16).reshape(meta['tensors'][name]['shape'])
            full[name] = base.restore(torch, cpu, meta['tensors'][name]); del cpu
        full_reference = torch.frombuffer(reference_buffers['gQ'], dtype=torch.float32).reshape(1, 32, 1924, 512).cuda()
        require(bool(torch.isfinite(full_reference).all()), 'Finite entire retained global FP32 gQ')
        whole_rms = full_reference.square().mean().sqrt()
        sys.path.insert(0, str(ROOT/'grpo_workstation_lab/adapters')); import gemma_tiled_efficient_training_v8 as native
        for index, tile in enumerate(plan['tiles']):
            target = next(x for x in higher['rows'] if x['row_id'] == tile['row_id'])
            old = [x for x in retained['cases'] if x['row_id'] == tile['row_id']]
            require(len(old) == 2 and old[0]['FP32_incoming_sha256'] == old[1]['FP32_incoming_sha256'], 'Original exact incoming repeats')
            first = None
            for repeat in range(2):
                result = run_tile(torch, native, candidate, base, base_source, D, selected, full, full_reference, whole_rms,
                    tile, buffers[f'{index}.gQ'], target, old[repeat])
                result['repeat'] = repeat
                if first is not None:
                    require(result['original_native_same_call_sha256'] == first['original_native_same_call_sha256']
                            and all(result['centered_outputs'][name]['full_tile_sha256'] == first['centered_outputs'][name]['full_tile_sha256'] for name in ('FP32', 'BF16')),
                            'Exact native and full centered two-repeat identity')
                else: first = result
                report['cases'].append(result)
        report.update(status='CENTERED_FULL_gQ_DIAGNOSTIC_COMPLETE_ALL_QUALIFICATION_HELD', full_native_calls=4, full_centered_gQ_calls=4,
            selected_row_screen_pass=all(not case['centered_outputs'][name]['selected_Decimal120']['unchanged_0_01_row_failure_diagnostic'] for case in report['cases'] for name in ('FP32', 'BF16')),
            sampled_retained_FP32_absolute_pass=all(case['centered_outputs'][name]['retained_FP32_absolute']['passed'] for case in report['cases'] for name in ('FP32', 'BF16')),
            full_VJP_consistency='UNKNOWN: gK/gV remain native; manual-P gQ has no admitted common forward derivative.',
            Decimal_whole_component_coordinate_gate='UNKNOWN: two selected rows do not provide higher-reference whole-component RMS.',
            peak_allocator_bytes=torch.cuda.max_memory_allocated(), small_source_metadata_bytes=budget[0],
            scope='Two original four-head tiles, each native then new manual-P centered gQ, twice. No timing comparison, full outer backward, learner update or qualification.')
    except BaseException as error:
        report['primary_error'] = type(error).__name__+': '+str(error)
        error.__traceback__ = error.__context__ = error.__cause__ = None; primary = error
    finally:
        def cleanup(name, function):
            try: return function()
            except BaseException as error: report['secondary_cleanup_errors'].append(name+': '+type(error).__name__+': '+str(error))
        if flags is not None:
            before = len(report['secondary_cleanup_errors']); cleanup('flags', lambda: D.restore_flags(torch, flags))
            report['flags_restored'] = before == len(report['secondary_cleanup_errors'])
        if torch is not None and cleanup('CUDA_initialized', torch.cuda.is_initialized) is True:
            full = buffers = reference_buffers = full_reference = whole_rms = cpu = None
            cleanup('gc', gc.collect); cleanup('CUDA_sync', torch.cuda.synchronize)
            cleanup('CUBLAS_workspace', torch._C._cuda_clearCublasWorkspaces); cleanup('empty_cache', torch.cuda.empty_cache)
            report['final_allocator_bytes'] = cleanup('allocator', torch.cuda.memory_allocated)
            report['owned_allocator_cleanup_pass'] = initial is not None and report['final_allocator_bytes'] == initial
        report['whole_worker_seconds'] = time.monotonic()-began
        try:
            output.mkdir(exist_ok=False); body = json.dumps(report, indent=2, allow_nan=False)+'\n'; require(len(body.encode()) <= 2**20, 'Report1MiB')
            (output/'centered-full-gQ.json').write_text(body)
        except BaseException as error:
            report['secondary_cleanup_errors'].append('report: '+type(error).__name__+': '+str(error))
            print(json.dumps(dict(primary_error=report.get('primary_error'), secondary_cleanup_errors=report['secondary_cleanup_errors'], receipt_written=False)), file=sys.stderr)
        done.set(); signal.alarm(0)
    if primary is not None: raise primary from None
    require(not report['secondary_cleanup_errors'] and report.get('flags_restored') and report.get('owned_allocator_cleanup_pass'), 'Restored flags/zero owned allocator')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path); args = parser.parse_args()
    if not args.run: print('{"default_off":true,"framework_GPU_calls":0,"payload_bytes_read":0}')
    else: run(args.plan, args.output)
