"""Default-off CPU readout: repeatability, full same-input FP64 accuracy and cost.

The old q.B, TC, native zero-row and whole-training quality failures remain.
One retained GQA group cannot identify the whole-model first cause.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

from sft31_sdpa_split1_probe_v3_resume_20261008 import (
    HERE, ROOT, PREP, ADMITTED, ARMS, TARGET, BUDGET, SCALED_SCHEMA, bind_scaled_backward, require, read, sha, write,
)

CPU_PREP = HERE / 'sft31-sdpa-split1-readout-resume-20261008-preparation-v3.json'
CPU_ADMITTED = HERE / 'sft31-sdpa-split1-readout-resume-20261008-admitted-plan-v4.json'
MANIFEST = HERE / 'sft31-sdpa-split1-resume-20261008-manifest-v4.json'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/sft31_sdpa_split1_resume_20261008_gpu1_v4'
CPU_BUDGET = {'threads': 1, 'RAM_GiB': 2, 'worker_seconds': 110, 'external_seconds': 120}
POLICY = {'bf16_ulp_multiplier': 1.5, 'global_rms_allowance': 1e-6, 'row_rmse_multiplier': 0.0045}


def array(path, name):
    import numpy as np
    with Path(path).open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        entries = json.loads(stream.read(size))
    item = entries[name]
    dtype = {'BF16': '<u2', 'F32': '<f4', 'F64': '<f8'}[item['dtype']]
    left, right = item['data_offsets']
    require(right - left == math.prod(item['shape']) * np.dtype(dtype).itemsize, 'Represented tensor bytes')
    return np.memmap(path, mode='r', dtype=dtype, offset=8 + size + left, shape=item['shape'])


def values(raw):
    import numpy as np
    return (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64) if raw.dtype == np.dtype('<u2') else raw.astype(np.float64)


def admission(path):
    require(path.resolve() == CPU_ADMITTED, 'Exact CPU root plan')
    plan, prep = read(path), read(CPU_PREP)
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and set(plan) - set(prep) == {'root_source_admission'}, 'Exact CPU root additions')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'source_sha256', 'operation'):
            require(plan[key] == value, 'Protected CPU preparation: ' + key)
    require(plan['CPU_budget'] == CPU_BUDGET and plan['policy'] == POLICY and prep['operation'] is None,
            'Fixed CPU resources/numerical policy')
    binding = plan['operation']
    require(set(binding) == {'preparation', 'admitted_plan', 'manifest', 'job'}
            and binding['preparation'] == {'path': str(PREP), 'sha256': sha(PREP)}
            and binding['admitted_plan'] == {'path': str(ADMITTED), 'sha256': sha(ADMITTED)}
            and binding['manifest'] == {'path': str(MANIFEST), 'sha256': sha(MANIFEST)}
            and binding['job'] == str(JOB), 'Exact prospective GPU binding')
    root = plan['root_source_admission']
    expected = {**prep['source_sha256'], str(CPU_PREP): sha(CPU_PREP), root['path']: root['sha256'],
                str(ADMITTED): sha(ADMITTED), str(MANIFEST): sha(MANIFEST)}
    require(plan['source_sha256'] == expected, 'Exact CPU source closure')
    for name, digest in expected.items():
        require(sha(name) == digest, 'CPU source/operation pin changed: ' + name)
    from sft31_sdpa_split1_probe_v3_resume_20261008 import admission as operation_admission
    op = operation_admission(ADMITTED)
    manifest, launch, receipt = read(MANIFEST), read(JOB / 'launch.json'), read(JOB / 'receipt.json')
    command = [str(ROOT / 'benchmarks/.venv/bin/python'), str(HERE / 'sft31_sdpa_split1_probe_v3_resume_20261008.py'),
               '--run', '--plan', str(ADMITTED), '--output', '{output}']
    expanded = [x.replace('{output}', str(JOB / 'worker')) for x in command]
    require(read(JOB / 'job.json') == manifest and sha(JOB / 'job.json') == launch['job_sha256']
            and manifest['label'] == receipt['label'] == JOB.name
            and manifest['command'] == command and launch['command'] == receipt['command'] == expanded,
            'Actual job/label/executed argv')
    require(manifest['kind'] == 'diagnostic' and manifest['diagnostic_timing'] is True
            and manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [1]
            and manifest['cpu_threads'] == manifest['worker_threads'] == 1
            and manifest['max_ram_gib'] == 16 and manifest['timeout_seconds'] == 120
            and manifest['max_gpu_memory_mib'] == {'1': 4096}
            and manifest['environment'] == {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, 'Exact isolated resource contract')
    closure = {**op['source_sha256'], **op['fixture_sha256'], **op['reference_sha256'], str(ADMITTED): sha(ADMITTED)}
    require(manifest['source_sha256'] == launch['source_sha256'] == closure, 'Actual archived inventory')
    for name, digest in closure.items():
        require(sha(name) == digest and sha(JOB / 'sources' / digest) == digest, 'Executed source archive: ' + name)
    require(receipt['reason'] == 'completed' and receipt['exit_code'] == 0 and receipt['timed_out'] is False
            and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 120,
            'Clean bounded isolated completion')
    runtime = read(JOB / 'worker/split1-probe.json')
    require(read(JOB / 'worker/executed-plan.json') == op
            and runtime['status'] == 'COMPLETED_SAME_INPUT_THREE_ARM_OPERATION'
            and runtime['plan_sha256'] == sha(ADMITTED) and runtime['flags_restored'] is True
            and runtime['native_scaled_backward_schema'] == SCALED_SCHEMA
            and runtime['training_calls'] == runtime['optimizer_calls'] == 0
            and all(runtime[key] is False for key in ('whole_model_cause_proved', 'training_quality_qualified',
                'full_TC_gradient_qualified', 'promotion')), 'Actual unqualified runtime contract')
    r = runtime['resources']
    require(r['affinity'] == launch['cores'] and len(r['affinity']) == 1
            and r['Torch_threads'] == r['Torch_interop_threads'] == 1 and r['capability'] == TARGET['capability']
            and r['actual_UUID'].removeprefix('GPU-').lower() == TARGET['UUID'].removeprefix('GPU-').lower()
            and 0 < r['wall_seconds'] <= 110 and 0 < r['peak_RSS_bytes'] <= 16 * 2**30
            and 0 < r['allocated_bytes'] <= r['reserved_bytes'] <= 3.5 * 2**30,
            'Actual CPU/GPU target/cost/memory')
    require(launch['environment']['CUDA_VISIBLE_DEVICES'] == TARGET['UUID']
            and launch['environment']['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8', 'Actual inherited environment')
    signature_contract(runtime)
    witness_contract(op, runtime)
    return plan, op, runtime, receipt



def signature_contract(runtime):
    names = ('grad_out_', 'query', 'key', 'value', 'attn_bias', 'out', 'logsumexp',
             'philox_seed', 'philox_offset', 'dropout_p', 'grad_input_mask', 'is_causal')
    for record in runtime['records']:
        signatures = record['dispatch_signatures']
        require(len(signatures) == 4, 'All four actual dispatch call signatures')
        for signature in signatures:
            require(set(signature) == {'positional_count', 'keyword_names'}
                    and type(signature['positional_count']) is int
                    and 0 <= signature['positional_count'] <= 12
                    and signature['keyword_names'] == sorted(set(signature['keyword_names']))
                    and 'scale' in signature['keyword_names']
                    and set(signature['keyword_names']) <= set(names) | {'scale'},
                    'Exact schema actual call metadata')
            count = signature['positional_count']
            positional = [object() for _ in range(count)]
            keywords = {name: object() for name in signature['keyword_names']}
            try:
                bind_scaled_backward(*positional, **keywords)
            except TypeError as error:
                raise ValueError('Actual call metadata cannot bind pinned schema') from error


def witness_contract(op, runtime):
    import numpy as np
    metadata = read(op['fixture']['metadata'])
    inputs = {}
    shapes = {'Q': [1, 32, 2047, 512], 'K': [1, 4, 2047, 512],
              'V': [1, 4, 2047, 512], 'gO': [1, 2047, 32, 512]}
    require(set(runtime['input_witnesses']) == set(shapes), 'All original input witnesses')
    for name, shape in shapes.items():
        raw = array(op['fixture']['arrays'], 'attention.' + name)
        require(list(raw.shape) == shape and raw.dtype == np.dtype('<u2'), 'Original represented BF16 fixture geometry')
        layout = metadata['layouts']['attention.' + name]
        expected = {'shape': shape, 'stride': layout['stride'], 'storage_offset': layout['storage_offset'],
                    'sha256': hashlib.sha256(memoryview(raw)).hexdigest(), 'restored_exact': True}
        require(runtime['input_witnesses'][name] == expected, 'Independently rehashed original restored input: ' + name)
        inputs[name] = raw
    specs = ((12, 1024, 2047), (8, 1024, 2047), (12, 0, 1024), (8, 0, 1024))
    expected_calls = []
    for head, start, end in specs:
        same = {'Q': inputs['Q'][:, head:head+4, start:end],
                'K': np.repeat(inputs['K'][:, 1:2, :end], 4, axis=1),
                'V': np.repeat(inputs['V'][:, 1:2, :end], 4, axis=1),
                'gO': inputs['gO'][:, start:end, head:head+4].transpose(0, 2, 1, 3)}
        expected_calls.append({name: {'shape': list(raw.shape), 'sha256': hashlib.sha256(
            memoryview(np.ascontiguousarray(values(raw).astype('<f4')))).hexdigest()} for name, raw in same.items()})
    for record in runtime['records']:
        consumed = record['consumed_F32_input_witnesses']
        require(len(consumed) == (4 if record['repeat'] == 0 else 0), 'All actual native F32 consumed-input witness calls')
        for call, expected in zip(consumed, expected_calls):
            require(set(call) == {'Q', 'K', 'V', 'gO'}, 'Complete native consumed operands')
            for name, represented in expected.items():
                witness = call[name]
                require(set(witness) == {'shape', 'stride', 'storage_offset', 'dtype', 'sha256', 'finite'}
                    and witness['shape'] == represented['shape'] and witness['sha256'] == represented['sha256']
                    and witness['dtype'] == 'torch.float32' and witness['finite'] is True
                    and len(witness['stride']) == 4 and all(type(x) is int and x >= 0 for x in witness['stride'])
                    and type(witness['storage_offset']) is int and witness['storage_offset'] >= 0,
                    'Actual native represented F32 input differs from retained BF16 source: ' + name)
    return expected_calls


def reference(op):
    import numpy as np
    path = op['fixture']['arrays']
    q = values(array(path, 'attention.Q')[0, 8:16])
    k, v = [values(array(path, 'attention.' + name)[0, 1]) for name in ('K', 'V')]
    incoming = values(array(path, 'attention.gO')[0, :, 8:16]).transpose(1, 0, 2)
    ref = {'Y': np.empty((1, 2047, 8, 512), dtype=np.float64),
           'gQ': np.empty((1, 8, 2047, 512), dtype=np.float64)}
    for name in ('gK', 'gV'):
        ref[name] = np.array(array(op['full_KV_reference']['proof'], name + '_reference64')[:, 1:2])
    checks = []
    for head in range(8):
        score = q[head] @ k.T
        for row in range(2047):
            score[row, row+1:] = -np.inf
        p = np.exp(score - score.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        dp = incoming[head] @ v.T
        residual = dp - dp[np.arange(2047), p.argmax(axis=1)][:, None]
        ds = p * (residual - np.sum(p * residual, axis=1, keepdims=True))
        ref['Y'][0, :, head] = p @ v
        ref['gQ'][0, head] = ds @ k
        for row, dim in ((0, 0), (1024, 0), (2046, 511)):
            terms = ds[row] * k[:, dim]
            value = float(ref['gQ'][0, head, row, dim])
            accurate = math.fsum(terms.tolist())
            bound = float(8 * np.finfo(np.float64).eps * 2047 * np.abs(terms).sum())
            require(abs(value - accurate) <= max(bound, 1e-30), 'FP64 full contraction/fSum consistency')
            checks.append({'head': 8 + head, 'row': row, 'feature': dim, 'absolute_difference': abs(value - accurate), 'conditional_dot_bound': bound})
    for index, (head, start, end) in enumerate(((4, 1024, 2047), (0, 1024, 2047), (4, 0, 1024), (0, 0, 1024))):
        ref[f'raw{index}.gQ_F32'] = ref['gQ'][:, head:head+4, start:end]
    # Existing selected-row references are reused to cross-check the expanded
    # reference, rather than silently replacing the represented input contract.
    with np.load(op['selected_reference']['proof']) as old:
        expected = old['reference64'][8:16]
        actual = ref['gQ'][0][:, old['rows']]
        require(np.allclose(actual, expected, rtol=1e-10, atol=1e-12), 'Existing same-input FP64 reference agreement')
    return ref, checks


def errors(actual, expected):
    import numpy as np
    e = actual - expected
    rms = math.sqrt(float(np.mean(expected**2)))
    rows = expected.reshape(-1, 512)
    row_error = np.sqrt(np.mean(e.reshape(-1, 512)**2, axis=-1))
    row_rms = np.sqrt(np.mean(rows**2, axis=-1))
    worst = np.argpartition(np.abs(e).reshape(-1), -12)[-12:]
    return {'elements': int(e.size), 'RMS_error': math.sqrt(float(np.mean(e**2))),
            'reference_RMS': rms, 'relative_L2': float(np.linalg.norm(e) / np.linalg.norm(expected)) if rms else None,
            'absolute_error_quantiles_p50_p95_p99_max': np.quantile(np.abs(e), [.5, .95, .99, 1]).tolist(),
            'max_row_RMSE_over_row_RMS': float(np.max(np.divide(row_error, row_rms, out=np.zeros_like(row_error), where=row_rms != 0))),
            'zero_reference_rows': int(np.count_nonzero(row_rms == 0)),
            'nonzero_error_on_zero_reference_rows': int(np.count_nonzero((row_rms == 0) & (row_error > 0))),
            'largest_absolute_errors': [{'flat_index': int(i), 'reference': float(expected.reshape(-1)[i]),
                'actual': float(actual.reshape(-1)[i]), 'error': float(e.reshape(-1)[i])}
                for i in sorted(worst.tolist(), key=lambda i: -abs(float(e.reshape(-1)[i])))]}


def assess(plan, op, runtime):
    import numpy as np
    from sft31_sdpa_fp64_reference_v1 import metrics
    ref, checks = reference(op)
    root = (JOB / 'worker').resolve()
    require([(x['repeat'], x['arm']) for x in runtime['records']] == [(r, a) for r in range(3) for a in ARMS], 'Exactly three interleaved proof repeats')
    accuracy, repeats, grids, hashes = {}, {}, {}, {}
    for record in runtime['records']:
        path = Path(record['proof']).resolve()
        require(path.is_relative_to(root) and sha(path) == record['proof_sha256'], 'Actual proof path/pin')
        with path.open('rb') as stream:
            entries = json.loads(stream.read(int.from_bytes(stream.read(8), 'little')))
        names = set(ref) if record['repeat'] == 0 else {'Y', 'gQ', 'gK', 'gV'}
        require(set(entries) == set(record['tensor_sha256']) == names, 'Complete returned/raw proof inventory')
        hashes[record['arm'], record['repeat']] = {}
        component = {}
        for name in sorted(names):
            raw = array(path, name)
            require(raw.shape == ref[name].shape and entries[name]['dtype'] == ('F32' if name.startswith('raw') else 'BF16')
                    and hashlib.sha256(memoryview(raw)).hexdigest() == record['tensor_sha256'][name], 'Actual represented proof bytes/shape')
            actual = values(raw)
            require(bool(np.isfinite(actual).all()), 'Actual full finite proof')
            hashes[record['arm'], record['repeat']][name] = record['tensor_sha256'][name]
            if record['repeat'] == 0:
                if name.startswith('raw'):
                    component[name] = errors(actual, ref[name])
                    component[name]['raw_FP32_accuracy_gate'] = None
                else:
                    matrix = ref[name].reshape(1, -1, 512)
                    component[name], _, _ = metrics(matrix, actual.reshape(matrix.shape),
                        list(range(matrix.shape[1])), [0], POLICY)
        if record['repeat'] == 0:
            accuracy[record['arm']] = component
            item = record['trace']
            trace = Path(item['path']).resolve()
            require(trace.is_relative_to(root) and sha(trace) == item['sha256'], 'Actual trace pin/path')
            kernels = [x for x in read(trace)['traceEvents'] if x.get('cat') == 'kernel' and 'fmha_cutlassB' in x.get('name', '')]
            require(len(kernels) == 4, 'All four original reverse-query/head-gang native kernels')
            grid = [x['args']['grid'] for x in kernels]
            require(all(g[1:] == [4, 1] and 1 <= g[0] <= 32 for g in grid), 'Pinned native split-key grid derivation')
            if record['arm'] != 'default':
                require(all(g[0] == 1 for g in grid), 'Actual local/deterministic one-key-split route')
            grids[record['arm']] = {'grid': grid, 'names': [x['name'] for x in kernels]}
    for arm in ARMS:
        repeats[arm] = {name: len({hashes[arm, r][name] for r in range(3)}) == 1 for name in ('Y', 'gQ', 'gK', 'gV')}
    local_matches_deterministic = {name: hashes['local_split1', 0][name] == hashes['scoped_determinism', 0][name] for name in ref}
    timings = runtime['timings']
    require(set(timings) == set(ARMS) and all(len(v) == 3 and all(0 < t < 110 for t in v) for v in timings.values()), 'Three interleaved complete API timing samples')
    reference_path = Path(plan['new_reference_artifact']).resolve()
    require(reference_path.parent == HERE and not reference_path.exists(), 'Append-only retained new full reference')
    with reference_path.open('xb') as stream:
        np.savez(stream, Y_reference64=ref['Y'], gQ_reference64=ref['gQ'])
    return {'schema': 'sft31_native_sdpa_local_split1_independent_readout_v1', 'status': 'SAME_INPUT_REPEATABILITY_ACCURACY_AND_COST_ASSESSED',
        'new_full_Y_gQ_reference': {'path': str(reference_path), 'sha256': sha(reference_path), 'represented_fixture_sha256': op['fixture_sha256'], 'full_KV_reference_recomputed': False},
        'actual_native_consumed_F32_inputs_rehashed_against_same_BF16_fixture': True,
        'repeatability': repeats, 'local_vs_scoped_determinism_exact': local_matches_deterministic,
        'full_same_input_FP64': accuracy, 'FP64_final_contraction_fsum_checks': checks, 'actual_split_key_kernels': grids,
        'complete_original_API_seconds': timings, 'complete_API_medians_seconds': {a: float(np.median(timings[a])) for a in ARMS},
        'policy_declared_before_GPU_and_reference_evaluation': POLICY,
        'scope': 'All2047tokens/all512features: represented eight query heads8:16 sharing KV1; ideal FP64Y/dQ and retained fullFP64shared dK/dV plus actual four reverse-tile/head-gang rawF32dQ. Existing sampled dQ and fullKV same-input references are reused. No full-model/full32head claim.',
        'timing_limit': 'Unprofiled entire original attention8 API costs include packing, allocations, recomputed forward, offload/restore and CPU KV sums. Each arm has an equal dispatch observer; fixture upload and proof/profiler costs are reported through the separate worker receipt. Shared-system contention and standalone allocation differ from full training; no selected training throughput claim.',
        'old_strict_qB_TC_native_zero_row_and_training_failures_retained': True,
        'whole_model_first_cause_proved': False, 'full_TC_gradient_qualified': False,
        'training_quality_qualified': False, 'automatic_promotion': False, 'GPU_calls_in_reader': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_calls":0}')
        return
    require(len(os.sched_getaffinity(0)) == 1 and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only one-core environment')
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        require(os.environ.get(key) == '1', 'One-thread FP64 math')
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('SDPA FP64 CPU110s')))
    signal.alarm(110)
    start = time.monotonic()
    plan, op, runtime, receipt = admission(args.plan)
    report = assess(plan, op, runtime)
    report['GPU_receipt'] = receipt
    report['CPU_resources'] = {'seconds': time.monotonic() - start, 'affinity': sorted(os.sched_getaffinity(0)),
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'framework_imports': 0, 'GPU_calls': 0}
    write(args.output.resolve(), report)


if __name__ == '__main__':
    main()
