"""Held native-only repeatability/first-query diagnostic on retained BF16 fixtures."""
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
PREP = HERE / (PREFIX + 'numerical-localization-preparation-v3.json')
AP = HERE / (PREFIX + 'numerical-localization-admitted-plan-v3.json')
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
    require(plan['sequence'] == [False, True] and plan['repeats_each'] == 2,
            'Default-off versus strict deterministic; no warn-only fallback')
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


def first_query(torch, result, fixture, reference, meta):
    groups = meta['groups']
    expected_y = fixture['V'][:, :, 0].repeat_interleave(groups, dim=1).to('cuda:0')
    gq = result['gQ'][:, :, 0]
    return dict(exact_q0_gQ_zero=bool((gq == 0).all()), q0_gQ_max_abs=float(gq.abs().max()),
                nonzero_q0_heads=torch.nonzero((gq != 0).any(-1)[0]).flatten().to('cpu').tolist(),
                stored_FP32_q0_gQ_exact_zero=bool((reference['gQ'][:, :, 0] == 0).all()),
                exact_q0_Y_equals_represented_V=bool((result['Y'][:, 0] == expected_y).all()),
                scope='Unchanged T1924 full operation q0 slice; full gK includes other queries and is not expected zero.')


def sample_outliers(result, reference, prior_case):
    samples = {}
    for name in ('Y', 'gQ', 'gK', 'gV'):
        coordinates = prior_case['metrics'][name]['native_reference']['first32_coordinate_outliers']
        samples[name] = [dict(coordinate=c, native=float(result[name][tuple(c)]),
                             retained_FP32=float(reference[name][tuple(c)])) for c in coordinates]
    return samples


def singleton(torch, native, fixture, meta, enabled):
    """Actual q0 values/incoming gradients, isolated one query/one key; a separate shape."""
    tiny_fixture, tiny_meta = {}, dict(meta, mask_length=1)
    tiny_meta['tensors'] = {}
    for name in ('Q', 'K', 'V', 'gO'):
        value = (fixture[name][:, :1] if name == 'gO' else fixture[name][:, :, :1]).contiguous()
        tiny_fixture[name] = value
        tiny_meta['tensors'][name] = dict(meta['tensors'][name], shape=list(value.shape),
            stride=list(value.stride()), represented_sha256=base.represented_digest(value, torch))
    with deterministic_scope(torch, enabled):
        result, seconds = base.implementation(torch, native, tiny_fixture, tiny_meta)
    groups = meta['groups']
    y = tiny_fixture['V'][:, :, 0].repeat_interleave(groups, dim=1).to('cuda:0')
    row = dict(strict_deterministic=enabled, exact_gQ_zero=bool((result['gQ'] == 0).all()),
               exact_gK_zero=bool((result['gK'] == 0).all()),
               gQ_max_abs=float(result['gQ'].abs().max()), gK_max_abs=float(result['gK'].abs().max()),
               exact_Y_equals_V=bool((result['Y'][:, 0] == y).all()),
               seconds_diagnostic_only=seconds,
               scope='One valid key implies Y=V and dQ=dK=0 exactly. Isolated T1 shape is not a T1924 qualification.')
    return row


def delta_probe(torch, native, fixture, meta):
    """Inspect original FP32 efficient output versus two reduction organizations."""
    require(not torch.are_deterministic_algorithms_enabled(), 'Auxiliary FP32 GEMM outside strict mode')
    q, k, v = [fixture[n][:, :, :1].to('cuda:0', dtype=torch.float32) for n in ('Q', 'K', 'V')]
    incoming = fixture['gO'][:, :1].transpose(1, 2).to('cuda:0', dtype=torch.float32)
    output = native.kernel._attend(q, k, v, 0, 0, meta['window'], meta['scaling'])
    repeated_v = v.repeat_interleave(meta['groups'], dim=1)
    delta = (incoming * output).sum(-1)
    dp = incoming.matmul(repeated_v.transpose(-2, -1)).squeeze(-1)
    return dict(output_FP32_equals_represented_V=bool((output == repeated_v).all()),
                output_minus_V_max_abs=float((output - repeated_v).abs().max()),
                heads=[dict(head=h, dp_FP32_GEMM=float(dp[0, h, 0]),
                            delta_FP32_elementwise_sum=float(delta[0, h, 0]),
                            difference=float((dp - delta)[0, h, 0])) for h in range(32)],
                scope='Singleton retained q0 only; FP32 GEMM versus original output-based FP32 delta organization. '
                      'No LSE/kernel-internal instrumentation or new reference contraction; causal diagnosis only.')


def run_case(torch, native, fixture, meta, reference, prior_case, plan, case_report):
    stages, default_first = case_report['stages'], None
    for enabled in plan['sequence']:
        with deterministic_scope(torch, enabled):
            first, t1 = base.implementation(torch, native, fixture, meta)
            second, t2 = base.implementation(torch, native, fixture, meta)
        if not enabled:
            default_first = first
        metrics = {name: dict(repeat=base.errors(torch, second[name], first[name], paired=True),
                             retained_FP32=base.errors(torch, first[name], reference[name], paired=False),
                             versus_default=base.errors(torch, first[name], default_first[name], paired=True))
                   for name in ('Y', 'gQ', 'gK', 'gV')}
        stages.append(dict(strict_deterministic=enabled, metrics=metrics,
            first_query=first_query(torch, first, fixture, reference, meta),
            prior_outlier_samples=sample_outliers(first, reference, prior_case),
            host_seconds_diagnostic_only=[t1, t2], native_only=True,
            scope='Same represented inputs/strides/gO/callers and original native8; strict flag changes reduction cohort.'))
        del second, metrics
        if enabled:
            del first
    del default_first
    for enabled in plan['sequence']:
        case_report['singleton'].append(singleton(torch, native, fixture, meta, enabled))
    case_report['FP32_delta_probe'] = delta_probe(torch, native, fixture, meta)


def run(plan_path, output):
    started = time.monotonic()
    done = threading.Event()
    threading.Thread(target=lambda: (done.wait(60) or os._exit(124)), daemon=True).start()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Whole localization60s')))
    signal.alarm(60)
    report = dict(status='FAILED_LOCALIZATION_SETUP_OR_OPERATION', numerical_qualified=False,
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
        prior = json.loads(Path(plan['prior_operation']['path']).read_text())
        for kind, metadata in old_plan['capture_join']['metadata'].items():
            meta = json.loads(Path(metadata['path']).read_text())
            fixture = load_file(meta['payload']['path'], device='cpu')
            reference = load_file(plan['retained_references'][kind]['path'], device='cuda:0')
            prior_case = next(c for c in prior['cases'] if c['kind'] == kind)
            case_report = dict(kind=kind, stages=[], singleton=[])
            report['cases'].append(case_report)
            run_case(torch, native, fixture, meta, reference, prior_case, plan, case_report)
            fixture, reference = None, None
            del prior_case
            gc.collect(); torch.cuda.synchronize()
        report.update(status='LOCALIZATION_DIAGNOSTIC_COMPLETE_ALL_QUALIFICATION_HELD',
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
                (output / 'localization.json').write_text(encoded)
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
