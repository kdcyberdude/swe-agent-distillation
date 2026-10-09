"""Held strict native versus GPU-accumulation residency diagnostic; all qualification held."""
import argparse
from contextlib import contextmanager
import gc
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-attention8-qualified-fixture-resume-20261010-'
PREP = HERE / (PREFIX + 'residency-strict-paired-preparation-v1.json')
AP = HERE / (PREFIX + 'residency-strict-paired-admitted-plan-v1.json')
ORIGINAL = HERE / 'sft31-current-attention8-qualified-fixture-resume-20261009-operation-v3.py'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load(ORIGINAL, 'frozen_failed_attention_operation_functions')
require, pinned = base.require, base.pinned


def admission(path):
    require(Path(path).resolve() == AP, 'Exact localization root plan')
    prep, plan = (json.loads(p.read_text()) for p in (PREP, path))
    require(set(plan) == set(prep) | {'root_source_admission'}
            and prep['default_off'] and not prep['dispatch_allowed']
            and not plan['default_off'] and plan['dispatch_allowed'], 'Explicit diagnostic admission')
    require(all(plan[k] == v for k, v in prep.items() if k not in ('default_off', 'dispatch_allowed')),
            'Protected retained inputs/reference/policy/cost')
    for item in plan['sources']:
        pinned(item)
    pinned(plan['root_source_admission'])
    old_plan = base.admission(Path(plan['original_operation_AP']['path']))
    require(old_plan['GPU'] == plan['GPU'] and old_plan['numerical_policy'] == plan['numerical_policy'],
            'Same original hardware, represented capture and numerical policy')
    for kind, reference in plan['retained_references'].items():
        pinned(reference)
    prior = json.loads(Path(plan['prior_operation']['path']).read_text())
    require(prior['numerical_qualified'] is False and prior['owned_allocator_cleanup_pass'] is True
            and len(prior['cases']) == 2, 'Failed numerical operation with complete reusable references')
    require(plan['sequence'] == [True] and plan['repeats_each'] == 2
            and plan['full_operations'] == 8 and plan['candidate_source'] == old_plan['candidate_source'],
            'Strict native2/candidate2 each case; same frozen residency-only candidate')
    closed = json.loads(Path(plan['closed_native_strict_diagnostic']['scalar_result']['path']).read_text())
    receipt = json.loads(Path(plan['closed_native_strict_diagnostic']['receipt']['path']).read_text())
    require(receipt['exit_code'] == 0 and closed['flags_restored']
            and closed['owned_allocator_cleanup_pass'] and not closed['secondary_cleanup_errors']
            and {case['kind'] for case in closed['cases']} == {'local', 'global'},
            'Actual closed native strict diagnostic and lifecycle prerequisite')
    for case in closed['cases']:
        stage = next(row for row in case['stages'] if row['strict_deterministic'] is True)
        require(all(metric['repeat']['passed'] and metric['repeat']['max_abs'] == 0.0
                    for metric in stage['metrics'].values()), 'Actual same-fixture strict native repeats exact')
    return plan, old_plan


@contextmanager
def deterministic_scope(torch, enabled):
    previous = (torch.are_deterministic_algorithms_enabled(),
                torch.is_deterministic_algorithms_warn_only_enabled())
    torch.use_deterministic_algorithms(enabled, warn_only=False)
    try:
        require(torch.are_deterministic_algorithms_enabled() is enabled
                and not torch.is_deterministic_algorithms_warn_only_enabled(), 'Exact scoped strict/false mode')
        yield
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])


def run_case(torch, native, candidate, fixture, meta, reference, case_report):
    # Exactly four original full operations per case; strict covers unchanged implementations.
    with deterministic_scope(torch, True):
        native1, nt1 = base.implementation(torch, native, fixture, meta)
        native2, nt2 = base.implementation(torch, native, fixture, meta)
        candidate1, ct1 = base.implementation(torch, candidate, fixture, meta)
        candidate2, ct2 = base.implementation(torch, candidate, fixture, meta)
    metrics = {}
    for name in ('Y', 'gQ', 'gK', 'gV'):
        metrics[name] = dict(
            native_repeat=base.errors(torch, native2[name], native1[name], paired=True),
            candidate_repeat=base.errors(torch, candidate2[name], candidate1[name], paired=True),
            paired=base.errors(torch, candidate1[name], native1[name], paired=True),
            native_reference=base.errors(torch, native1[name], reference[name], paired=False),
            candidate_reference=base.errors(torch, candidate1[name], reference[name], paired=False),
            native_SHA256=base.represented_digest(native1[name], torch),
            candidate_SHA256=base.represented_digest(candidate1[name], torch))
    case_report.update(metrics=metrics, strict_deterministic=True,
        paired_residency_diagnostic_passed=all(metric[key]['passed'] for metric in metrics.values()
            for key in ('native_repeat', 'candidate_repeat', 'paired')),
        shared_absolute_reference_screen_passed=all(metric[key]['passed'] for metric in metrics.values()
            for key in ('native_reference', 'candidate_reference')),
        exact_storage_equal_diagnostic=all(metric['native_SHA256'] == metric['candidate_SHA256']
            for metric in metrics.values()),
        native_host_seconds_diagnostic_only=[nt1, nt2], candidate_host_seconds_diagnostic_only=[ct1, ct2],
        full_operations_completed=4,
        scope='Same represented BF16 inputs/gO, strides, masks, callers and original partial attention arithmetic. '
              'Only same-order gradient-buffer accumulation residency changes. Old default outputs are a separate '
              'reduction cohort. Shared absolute failures retain all qualification holds; host timing is diagnostic.')
    del native1, native2, candidate1, candidate2, metrics


def run(plan_path, output):
    started = time.monotonic()
    done = threading.Event()
    threading.Thread(target=lambda: (done.wait(60) or os._exit(124)), daemon=True).start()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Whole localization60s')))
    signal.alarm(60)
    report = dict(status='FAILED_STRICT_PAIRED_RESIDENCY_SETUP_OR_OPERATION', numerical_qualified=False,
                  training_quality_qualified=False, performance_promotion=False, cases=[])
    torch, original_flags, initial = None, None, None
    fixture, reference = None, None
    primary_exception = None
    try:
        plan, old_plan = admission(plan_path)
        from e2b_actor_density_v1 import inherited_leases
        report['observed_lease_FDs'] = inherited_leases((1,))
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == plan['GPU']['UUID'], 'Exact inherited GPU1 lease')
        require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == plan['inherited_CUBLAS_WORKSPACE_CONFIG'],
                'Same V3 CUBLAS environment; no hidden determinism setup change')
        import torch
        import pynvml
        from safetensors.torch import load_file
        require(torch.version.git_version == old_plan['Torch_git'], 'Pinned installed Torch')
        torch.set_num_threads(1)
        props = torch.cuda.get_device_properties(0)
        require(str(props.uuid).lower().removeprefix('gpu-') == plan['GPU']['UUID'].lower().removeprefix('gpu-')
                and [props.major, props.minor] == plan['GPU']['capability'], 'Actual original GPU capability')
        original_flags = (torch.are_deterministic_algorithms_enabled(),
                          torch.is_deterministic_algorithms_warn_only_enabled(),
                          torch.backends.cuda.matmul.allow_tf32,
                          torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                          torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
        require(original_flags[:2] == (False, False), 'Original V3 default deterministic state')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        initial = torch.cuda.memory_allocated()
        pynvml.nvmlInit(); handle = pynvml.nvmlDeviceGetHandleByUUID(plan['GPU']['UUID'])
        board_initial = pynvml.nvmlDeviceGetMemoryInfo(handle).used
        def guard():
            while not done.wait(0.05):
                rss = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
                if (rss > 4 * 2**30 or torch.cuda.memory_allocated() > 3 * 2**30
                        or pynvml.nvmlDeviceGetMemoryInfo(handle).used - board_initial > 4 * 2**30):
                    os._exit(125)
        threading.Thread(target=guard, daemon=True).start()
        sys.path.insert(0, str(base.ROOT / 'grpo_workstation_lab/adapters'))
        import gemma_tiled_efficient_training_v8 as native
        candidate = base.load(plan['candidate_source']['path'], 'held_strict_native_v8_GPU_accumulation')
        for kind, metadata in old_plan['capture_join']['metadata'].items():
            meta = json.loads(Path(metadata['path']).read_text())
            fixture = load_file(meta['payload']['path'], device='cpu')
            reference = load_file(plan['retained_references'][kind]['path'], device='cuda:0')
            case_report = dict(kind=kind, metrics={}, full_operations_completed=0)
            report['cases'].append(case_report)
            run_case(torch, native, candidate, fixture, meta, reference, case_report)
            fixture, reference = None, None
            gc.collect(); torch.cuda.synchronize()
        report.update(status='STRICT_PAIRED_RESIDENCY_DIAGNOSTIC_COMPLETE_ALL_QUALIFICATION_HELD',
                      paired_residency_diagnostic_passed=all(case['paired_residency_diagnostic_passed'] for case in report['cases']),
                      shared_absolute_reference_screen_passed=all(case['shared_absolute_reference_screen_passed'] for case in report['cases']),
                      full_operations_completed=sum(case['full_operations_completed'] for case in report['cases']),
                      peak_allocator_bytes=torch.cuda.max_memory_allocated(), references_reused_no_recompute=True)
    except BaseException as error:
        report['primary_error'] = type(error).__name__ + ': ' + str(error)
        # Store scalar cause and clear traceback before allocator cleanup; no live failing tensor frames.
        error.__traceback__ = None
        error.__context__ = None
        error.__cause__ = None
        primary_exception = error
    finally:
        report['secondary_cleanup_errors'] = []
        try:
            try:
                if original_flags is not None:
                    torch.use_deterministic_algorithms(original_flags[0], warn_only=original_flags[1])
                    torch.backends.cuda.matmul.allow_tf32 = original_flags[2]
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = original_flags[3]
                    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = original_flags[4]
                    report['flags_restored'] = (torch.are_deterministic_algorithms_enabled(),
                        torch.is_deterministic_algorithms_warn_only_enabled(), torch.backends.cuda.matmul.allow_tf32,
                        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction) == original_flags
            except BaseException as error:
                report['flags_restored'] = False
                report['secondary_cleanup_errors'].append('flag_restore: ' + type(error).__name__ + ': ' + str(error))
            try:
                if torch is not None and torch.cuda.is_initialized():
                    fixture, reference = None, None
                    gc.collect(); torch.cuda.synchronize()
                    torch._C._cuda_clearCublasWorkspaces(); torch.cuda.empty_cache()
                    report.update(initial_allocator_bytes=initial, final_allocator_bytes=torch.cuda.memory_allocated())
                    report['owned_allocator_cleanup_pass'] = initial is not None and report['final_allocator_bytes'] == initial
            except BaseException as error:
                report['owned_allocator_cleanup_pass'] = False
                report['secondary_cleanup_errors'].append('CUDA_cleanup: ' + type(error).__name__ + ': ' + str(error))
            report['whole_worker_seconds'] = time.monotonic() - started
            try:
                output.mkdir(exist_ok=False)
                encoded = json.dumps(report, indent=2, allow_nan=False) + '\n'
                require(len(encoded.encode()) <= 2**20, 'Bounded1MiB scalar diagnostic report')
                (output / 'residency-strict-paired.json').write_text(encoded)
            except BaseException as error:
                report['secondary_cleanup_errors'].append('report_write: ' + type(error).__name__ + ': ' + str(error))
                try:
                    print(json.dumps(dict(primary_error=report.get('primary_error'),
                                          secondary_cleanup_errors=report['secondary_cleanup_errors'],
                                          receipt_written=False)), file=sys.stderr)
                except BaseException:
                    pass
        finally:
            done.set(); signal.alarm(0)
    if primary_exception is not None:
        raise primary_exception from None
    require(not report['secondary_cleanup_errors'], 'Localization cleanup/report failure: '
            + '; '.join(report['secondary_cleanup_errors']))
    require(report.get('owned_allocator_cleanup_pass') and report.get('flags_restored'),
            'Localization setup/operation/cleanup complete; no numerical promotion')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_GPU_calls":0}')
    else:
        require(args.plan == AP and args.output, 'Exact held numerical diagnostic')
        run(args.plan, args.output)
