"""Default-off retained head0 MM/alignment screen; contraction accuracy only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREP = HERE / 'e2b-attention-bmm-alignment-resume-20261008-operation-preparation-v1.json'
UUID = 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'
CAPTURE_JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_bmm_alignment_actual_rank1_capture_resume_20261008_gpu1_v2'
NAMES = ('forward-QK', 'forward-AV', 'backward-AV-0', 'backward-AV-1', 'backward-QK-0', 'backward-QK-1')
POLICY = dict(coordinate_BF16_ULP=1.5, coordinate_full_case_RMS_allowance=1e-6,
              each_row_RMSE_over_reference_row_RMS=.0045, exact_zero_row_budget=0.,
              padding=(8, 16), timing_warmups=1, timing_repeats=3, stop_slower_ratio=1.10,
              retain_error_coordinates=32, generated_other_heads=False,
              full_SFT_or_attention_VJP_qualification=False)
sys.path[:0] = [str(HERE), str(ROOT / 'benchmarks/gpu_setup')]


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def padding_shape(a, b, alignment):
    require(alignment in (8, 16) and len(a) == len(b) == 2 and a[1] == b[0], 'Exact binary contraction')
    m, k, n = a[0], a[1], b[1]
    # Only the observed sequence dimensions are extended. The feature width stays 512.
    require(set((m, k, n)) <= {7437, 512}, 'Actual first global dimensions required')
    padded = [((x + alignment - 1) // alignment) * alignment if x == 7437 else x for x in (m, k, n)]
    return (padded[0], padded[1]), (padded[1], padded[2])


def plan_contract(prep, plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and plan['hold_reason'] is None
            and set(plan) - set(prep) == {'root_source_admission', 'capture_audit'},
            'Explicit root source and successful typed capture required')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'hold_reason', 'source_sha256'):
            require(plan[key] == value, 'Protected operation contract changed: ' + key)
    require(all(plan['source_sha256'].get(path) == digest for path, digest in prep['source_sha256'].items()),
            'Prepared source pin omitted or changed')
    for key in ('root_source_admission', 'capture_audit'):
        link = plan[key]
        require(set(link) == {'path', 'sha256'} and plan['source_sha256'].get(link['path']) == link['sha256'],
                'Actual pinned ' + key + ' required')


def capture_cases(plan):
    link = plan['capture_audit']
    require(sha(link['path']) == link['sha256'], 'Typed capture audit changed')
    audit = read(link['path'])
    require(audit['status'] == 'ACTUAL_RANK1_FIRST_GLOBAL_BMM_OPERANDS_RETAINED'
            and audit['capture_verified'] is True and audit['actual_payloads'] == 8
            and audit['GPU_receipt']['label'] == CAPTURE_JOB.name
            and audit['GPU_receipt']['exit_code'] == 0
            and audit['capture_result_sha256'] == sha(CAPTURE_JOB / 'worker/capture-result.json'),
            'Actual successful source-bound capture audit required')
    cases = {row['name']: row for row in audit['operations']}
    require(set(cases) == set(NAMES) and len(audit['operations']) == 6, 'All six actual contractions required')
    for name in NAMES:
        case = cases[name]
        path = CAPTURE_JOB / 'worker' / (name + '.safetensors')
        require(case['proof'] == {'path': str(path), 'sha256': sha(path)}
                and plan['source_sha256'].get(str(path)) == case['proof']['sha256'], 'Actual immutable fixture required')
        require(set(case['tensors']) == {'A', 'B', 'Y'} and all(
            t['represented_head'] == 0 and t['dtype'] == 'torch.bfloat16' and t['finite_checked'] is True
            for t in case['tensors'].values()), 'Only the retained actual BF16 head0 is replayed')
    return [cases[name] for name in NAMES]


def run(plan_path, output):
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('BMM operation120s')))
    signal.setitimer(signal.ITIMER_REAL, 120)
    plan = read(plan_path)
    plan_contract(read(PREP), plan)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == UUID and len(os.sched_getaffinity(0)) == 1,
            'Exactly one leased physical G1 and CPU required')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Frozen source or represented fixture changed: ' + path)
    cases = capture_cases(plan)
    require(not output.exists(), 'Fresh operation output required')
    output.mkdir()
    write(output / 'executed-plan.json', plan)
    from e2b_actor_density_v1 import inherited_leases, LAB, sample
    from e2b_owner_snapshot_v2 import check_owners
    leases = inherited_leases((1,))
    baseline = sample(LAB)
    require(all(row['type'] == 'G' for row in baseline['gpus'][1]['owners']), 'Foreign G1 compute before replay')
    baseline_used = baseline['gpus'][1]['memory_mib']

    def gate():
        snapshot, _ = check_owners(os.getpid(), (1,), baseline, output,
                                    graphics_exception=plan.get('graphics_session'))
        require(snapshot['gpus'][1]['memory_mib'] - baseline_used <= 12288, 'Actual added GPU cap exceeded')
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= 16 * 2**30, 'Host cost cap exceeded')
        require(time.monotonic() - began <= 120, 'Whole operation cost cap exceeded')

    import torch
    from safetensors.torch import load_file
    from e2b_query_tiled_attention_readout_resume_20261008 import summarize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
            and torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (12, 0), 'Pinned Torch and G1')
    torch.cuda.set_per_process_memory_fraction(11 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    flags = [(torch.backends.cuda.matmul, 'allow_tf32'), (torch.backends.cudnn, 'allow_tf32'),
             (torch.backends.cuda.matmul, 'allow_bf16_reduced_precision_reduction'),
             (torch.backends.cuda.matmul, 'allow_fp16_reduced_precision_reduction')]
    previous = [getattr(owner, name) for owner, name in flags]
    results, completed, error = [], False, None
    try:
        for owner, name in flags:
            setattr(owner, name, False)
        for case in cases:
            stored = load_file(case['proof']['path'], device='cpu')
            operands = []
            for key in ('A', 'B'):
                meta = case['tensors'][key]
                require(list(stored[key].shape) == meta['represented_shape'] and stored[key].dtype == torch.bfloat16,
                        'Actual represented fixture differs')
                value = torch.empty_strided(meta['shape'][1:], meta['stride'][1:], device='cuda', dtype=torch.bfloat16)
                value.copy_(stored[key])
                require(list(value.stride()) == meta['stride'][1:], 'Original head0 operand strides required')
                operands.append(value)
            a, b = operands
            def native_mm():
                return torch.mm(a, b)

            def native_bmm_onehead():
                return torch.bmm(a.unsqueeze(0), b.unsqueeze(0))[0]

            def padded(alignment):
                ashape, bshape = padding_shape(a.shape, b.shape, alignment)
                ap = torch.zeros(ashape, device='cuda', dtype=torch.bfloat16)
                bp = torch.zeros(bshape, device='cuda', dtype=torch.bfloat16)
                ap[:a.shape[0], :a.shape[1]].copy_(a)
                bp[:b.shape[0], :b.shape[1]].copy_(b)
                return torch.mm(ap, bp)[:a.shape[0], :b.shape[1]].contiguous()

            def timing(function):
                function()
                torch.cuda.synchronize()
                timings = []
                for _ in range(3):
                    first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    first.record()
                    result = function()
                    last.record()
                    last.synchronize()
                    timings.append(first.elapsed_time(last))
                    del result
                return dict(samples_ms=timings, median_ms=sorted(timings)[1], includes_materialization_and_crop=True)

            baseline_timing = timing(native_mm)
            timings = {'native_mm': baseline_timing}
            screened = {}
            require(padding_shape(a.shape, b.shape, 8) == padding_shape(a.shape, b.shape, 16),
                    'The observed 7437 extents give identical alignment8/16 shapes')
            candidates = (('native_bmm_onehead', native_bmm_onehead), ('padding8_mm', lambda: padded(8)))
            for arm, function in candidates:
                measure = timing(function)
                timings[arm] = measure
                ratio = measure['median_ms'] / baseline_timing['median_ms']
                screened[arm] = dict(status='STOPPED_CLEARLY_SLOWER' if ratio > 1.10 else 'TIMING_SCREEN_COMPLETE',
                                     ratio_to_native_mm=ratio, numerical_gate_not_evaluated=True)
            screened['padding16_mm'] = dict(status='IDENTICAL_SHAPE_AND_ARITHMETIC_ALIAS', measured_arm='padding8_mm',
                                            identical_padded_shapes=padding_shape(a.shape, b.shape, 16))
            # One F64 reference per actual contraction serves both controls and every promising arm.
            reference = torch.mm(a.double(), b.double())
            require(reference.dtype == torch.float64 and bool(torch.isfinite(reference).all()), 'Fresh represented F64 contraction')
            reference_cpu = reference.cpu().numpy()
            del reference
            numerical = {'captured_bmm_head0': summarize(reference_cpu, stored['Y'].view(torch.uint16).numpy())}
            native = native_mm()
            numerical['native_mm'] = summarize(reference_cpu, native.cpu().view(torch.uint16).numpy())
            native_repeat = native_mm()
            repeat_exact = torch.equal(native.view(torch.uint16), native_repeat.view(torch.uint16))
            if not repeat_exact:
                numerical['native_mm_repeat'] = summarize(reference_cpu, native_repeat.cpu().view(torch.uint16).numpy())
            del native, native_repeat
            for arm, function in candidates:
                ratio = screened[arm]['ratio_to_native_mm']
                if ratio <= POLICY['stop_slower_ratio']:
                    value = function()
                    numerical[arm] = summarize(reference_cpu, value.cpu().view(torch.uint16).numpy())
                    del value
                    screened[arm] = dict(status='SCREENED_AND_ASSESSED', ratio_to_native_mm=ratio,
                                         numerical_gate=numerical[arm]['coordinate_and_each_row_gates_pass'])
                gate()
            results.append(dict(name=case['name'], original_capture=case['proof'], actual_head=0,
                represented_inputs_and_incoming_from_actual_capture=True,
                original_A_metadata=case['tensors']['A'], original_B_metadata=case['tensors']['B'],
                reference='Fresh F64 torch.mm on identical represented BF16 A/B; reused for every arm of this contraction',
                timing=timings, numerical=numerical, screen=screened,
                native_mm_repeat_BF16_bytes_exact_diagnostic=repeat_exact,
                repeat_accuracy_reuses_identical_native_output=repeat_exact))
            del reference_cpu, stored, operands, a, b
            torch.cuda.empty_cache()
            gate()
        completed = True
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        for (owner, name), value in zip(flags, previous):
            setattr(owner, name, value)
        signal.setitimer(signal.ITIMER_REAL, 0)
        write(output / 'operation-result.json', dict(schema='e2b_attention_bmm_alignment_operation_v1',
            completed=completed, error=error, worker_sha256=sha(__file__), plan_sha256=sha(plan_path),
            inherited_leases=list(leases), UUID=UUID, physical_GPU=1, capability=[12, 0],
            CPU_affinity=sorted(os.sched_getaffinity(0)), torch_threads=torch.get_num_threads(),
            torch_interop_threads=torch.get_num_interop_threads(), Torch_git=torch.version.git_version,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            worker_seconds=time.monotonic() - began, cases=results, precision_flags_restored=True,
            actual_uncaptured_heads_repeated=False, controlled_timing=False,
            complete_attention_VJP_or_SFT_accuracy=False, quality_qualified=False, automatic_promotion=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}')
        return
    require(args.plan and args.output, 'Exact root plan and fresh output required')
    run(args.plan, args.output)


if __name__ == '__main__':
    main()
