"""Default-off actual-shape strict attention head-parallelism screen."""
import argparse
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
from types import FunctionType, SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-current-attention-native-order-replicas-resume-20261010-sm120-'
PREP = HERE / (PREFIX + 'preparation-v1.json')
AP = HERE / (PREFIX + 'admitted-plan-v1.json')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def admission(path):
    require(path.resolve() == AP, 'Exact root head-parallelism AP')
    prep, plan = (json.loads(p.read_text()) for p in (PREP, path))
    require(prep['default_off'] and not prep['dispatch_allowed']
            and not plan['default_off'] and plan['dispatch_allowed']
            and set(plan) == set(prep) | {'root_source_admission'}
            and all(plan[k] == v for k, v in prep.items()
                    if k not in ('default_off', 'dispatch_allowed')), 'Protected screen contract')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Pinned screen source: ' + path)
    for item in plan['retained_references'].values():
        require(Path(item['path']).stat().st_size == item['bytes'] and sha(item['path']) == item['sha256'], 'Pinned retained reference')
    review = plan['root_source_admission']
    require(sha(review['path']) == review['sha256']
            and json.loads(Path(review['path']).read_text())['source_review_passed'], 'Actual source/cost review')
    provenance = json.loads(Path(plan['capture_provenance']['path']).read_text())
    require(provenance['capture_provenance_passed'] and provenance['root_capture_review_eligible'], 'Earned capture provenance')
    producer = json.loads(Path(plan['retained_reference_producer']['path']).read_text())
    require(producer['owned_allocator_cleanup_pass'] and producer['numerical_qualified'] is False
            and len(producer['cases']) == 2, 'Actual retained reference producer and unchanged numerical hold')
    require({case['kind']: case['reference'] for case in producer['cases']} == plan['retained_references'], 'Exact producer reference files')
    original = json.loads(Path(plan['original_reference_AP']['path']).read_text())
    require(original['capture_join']['metadata'] == plan['metadata']
            and original['numerical_policy'] == plan['numerical_policy'], 'Same represented reference inputs and numerical contract')
    require(plan['head_chunks'] == [4, 32] and plan['full_operations'] == 8, 'Bounded native4/private32 screen')
    return plan


def private_backend(native, heads):
    """Private class/globals; original forward and imported modules stay untouched."""
    require(heads in (4, 32), 'Prepared head chunk only')
    cls = type('OwnedHeadParallelBackward', (native._ReleasedInputsBackward,), {})
    kernel = native.kernel
    if heads == 32:
        prior = SimpleNamespace(**{**vars(kernel.prior), 'KV_HEAD_CHUNK': 32})
        namespace = {**kernel._attend.__globals__, 'QUERY_HEAD_CHUNK': 32, 'prior': prior}
        attend = FunctionType(kernel._attend.__code__, namespace, kernel._attend.__name__, kernel._attend.__defaults__)
        kernel = SimpleNamespace(**{**vars(kernel), '_attend': attend})
    namespace = {**vars(native), '_ReleasedInputsBackward': cls,
                 'BACKWARD_QUERY_HEAD_CHUNK': heads, 'kernel': kernel}
    namespace['tiled_attention_forward'] = FunctionType(native.tiled_attention_forward.__code__, namespace,
        native.tiled_attention_forward.__name__, native.tiled_attention_forward.__defaults__)
    return SimpleNamespace(**namespace)


def run(path, output):
    started = time.monotonic()
    done = threading.Event()
    torch = old_flags = initial = scope = fixture = reference = results = prof = None
    primary = None
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Head screen90s')))
    signal.alarm(90)
    threading.Thread(target=lambda: (done.wait(90) or os._exit(124)), daemon=True).start()
    report = dict(status='HEAD_SCREEN_SETUP_OR_EXECUTION_FAILURE', cases=[],
                  qualification={k: False for k in ('numerical', 'pilot', 'performance', 'hardware_limit')})
    try:
        plan = admission(path)
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 2**20, 16 * 2**20))
        sys.path.insert(0, str(HERE))
        from e2b_actor_density_v1 import inherited_leases
        report['lease_FDs'] = inherited_leases((0,))
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == plan['GPU']['UUID']
                and os.environ.get('CUBLAS_WORKSPACE_CONFIG') is None, 'Actual GPU0/CUBLASNone inherited lease')
        import torch
        import pynvml
        from safetensors.torch import load_file
        require(torch.version.git_version == plan['Torch_git'], 'Actual Torch build')
        torch.set_num_threads(1)
        props = torch.cuda.get_device_properties(0)
        require(str(props.uuid).lower().removeprefix('gpu-') == plan['GPU']['UUID'].lower().removeprefix('gpu-')
                and [props.major, props.minor] == [12, 0], 'Actual SM120 allocation')
        sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
        import gemma_tiled_efficient_training_v8 as native
        strict = load(plan['strict_helper']['path'], 'owned_head_strict_helper')
        base = load(plan['operation_source']['path'], 'retained_attention_operation')
        profile = load(plan['profile_source']['path'], 'earned_attention_profile_functions')
        old_flags = strict.flags(torch)
        torch.use_deterministic_algorithms(False, warn_only=False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        initial = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByUUID(plan['GPU']['UUID'])
        board_initial = pynvml.nvmlDeviceGetMemoryInfo(handle).used
        def guard():
            while not done.wait(.05):
                rss = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
                if (rss > 4 * 2**30 or torch.cuda.memory_allocated() > 3 * 2**30
                        or pynvml.nvmlDeviceGetMemoryInfo(handle).used - board_initial > 4 * 2**30):
                    os._exit(125)
        threading.Thread(target=guard, daemon=True).start()
        phase_impl = profile.profiled_implementation(base, torch)
        output.mkdir(exist_ok=False)
        for kind, item in plan['metadata'].items():
            meta = json.loads(Path(item['path']).read_text())
            base.pinned(meta['payload'])
            base.pinned(plan['retained_references'][kind])
            require(meta['completed'] and meta['kind'] == kind and meta['mask_length'] == 1924
                    and meta['groups'] == (2 if kind == 'local' else 8)
                    and meta['tensors']['Q']['shape'][-1] == (256 if kind == 'local' else 512), 'Actual retained shape')
            fixture = load_file(meta['payload']['path'], device='cpu')
            reference = load_file(plan['retained_references'][kind]['path'], device='cuda:0')
            case = dict(kind=kind, variants=[])
            report['cases'].append(case)
            control = None
            for heads in plan['head_chunks']:
                backend = private_backend(native, heads)
                scope = strict.Scope(backend, torch, rank=0, mode='control' if heads == 4 else 'candidate')
                first, unprofiled_seconds = base.implementation(torch, backend, fixture, meta)
                scope.set_step(1, 0, meta['batch_sha256'], meta['initial_adapter_sha256'], 417)
                energy_before = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
                clock = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                        record_shapes=False, profile_memory=False, with_stack=False) as prof:
                    results, profiled_seconds = phase_impl(torch, backend, fixture, meta)
                energy_after = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
                trace = output / (kind + '-heads' + str(heads) + '-trace.json')
                prof.export_chrome_trace(str(trace))
                prof = None
                entry = dict(head_chunk=heads, unprofiled_host_seconds_diagnostic=unprofiled_seconds,
                    profiled_host_seconds_diagnostic=profiled_seconds, SM_clock_MHz_before=clock,
                    board_energy_joules=(energy_after - energy_before) / 1000,
                    energy_scope='NVML board counter around profiler; includes profiler/observer overhead and idle.',
                    profile=profile.summarize(trace), trace=dict(path=str(trace), sha256=sha(trace)),
                    strict_scope=scope.finish(True), metrics={})
                scope = None
                for name in ('Y', 'gQ', 'gK', 'gV'):
                    entry['metrics'][name] = dict(repeat=base.errors(torch, results[name], first[name], paired=True),
                        retained_FP32_reference=base.errors(torch, results[name], reference[name], paired=False),
                        strict4_pair_diagnostic=base.errors(torch, results[name],
                            (results if control is None else control)[name], paired=True),
                        SHA256=base.represented_digest(results[name], torch))
                require(strict.flags(torch) == [False] * 5, 'False5 after profiled backward and metrics')
                entry['original_forward_code_unchanged'] = backend.tiled_attention_forward.__code__ is native.tiled_attention_forward.__code__
                entry['private_backward_namespaces_only'] = True
                case['variants'].append(entry)
                first = None
                if heads == 4:
                    control, results = results, None
                else:
                    results = None
                gc.collect()
                torch.cuda.synchronize()
            control = fixture = reference = None
            gc.collect()
            torch.cuda.synchronize()
        report.update(status='ACTUAL_SM120_STRICT_HEAD_PARALLELISM_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD',
            full_operations_completed=8, references_computed=0, FP64_contractions=0,
            peak_allocator_bytes=torch.cuda.max_memory_allocated(),
            scope='Unchanged native forward; private backward32 changes head grouping and repeated-KV chunk limits. '
                  'Strict4 pairs use old residency tolerance only as diagnostics; this arithmetic change needs fresh qualification. '
                  'One unprofiled then profiled operation per variant, not ABBA or whole-training performance. '
                  'Retained independent FP32 reference uncertainty and prior absolute/zero failures remain held.')
    except BaseException as error:
        report['primary_error'] = dict(type=type(error).__name__, message=str(error))
        error.__traceback__ = error.__context__ = error.__cause__ = None
        primary = error
    finally:
        errors = []
        try:
            if scope:
                scope.finish(False)
        except BaseException as error:
            errors.append(dict(stage='strict_scope', type=type(error).__name__, message=str(error)))
        scope = fixture = reference = results = prof = None
        # Results retained for comparisons must be released on every error path.
        first = control = None
        gc.collect()
        try:
            if torch is not None and old_flags is not None:
                torch.use_deterministic_algorithms(old_flags[0], warn_only=old_flags[1])
                torch.backends.cuda.matmul.allow_tf32 = old_flags[2]
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = old_flags[3]
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = old_flags[4]
                report['flags_restored'] = strict.flags(torch) == old_flags
        except BaseException as error:
            errors.append(dict(stage='flags', type=type(error).__name__, message=str(error)))
        try:
            if torch is not None and torch.cuda.is_initialized():
                torch.cuda.synchronize()
                torch._C._cuda_clearCublasWorkspaces()
                torch.cuda.empty_cache()
                report['final_allocator_bytes'] = torch.cuda.memory_allocated()
                report['owned_allocator_cleanup_pass'] = initial is not None and report['final_allocator_bytes'] == initial
        except BaseException as error:
            errors.append(dict(stage='allocator', type=type(error).__name__, message=str(error)))
        report.update(secondary_cleanup_errors=errors, whole_worker_seconds=time.monotonic() - started)
        try:
            output.mkdir(exist_ok=True)
            body = json.dumps(report, indent=2, allow_nan=False) + '\n'
            require(len(body) < 2**20 and len(body.encode()) + sum(p.stat().st_size for p in output.iterdir()) <= 64 * 2**20, 'Report1MiB/total64MiB cap')
            (output / 'head-screen.json').write_text(body)
        except BaseException as error:
            errors.append(dict(stage='report', type=type(error).__name__, message=str(error)))
            print(json.dumps(dict(primary_error=report.get('primary_error'), secondary_cleanup_errors=errors)), file=sys.stderr)
        finally:
            done.set()
            signal.alarm(0)
    if primary:
        raise primary from None
    require(not errors and report.get('flags_restored') and report.get('owned_allocator_cleanup_pass'), 'Actual head screen cleanup')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_GPU_calls":0}')
    else:
        require(args.plan and args.output, 'Root head-screen command')
        run(args.plan, args.output)
