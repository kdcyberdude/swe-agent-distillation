"""Default-off prospective one-gang FP64 readout; original RMS anchor unchanged."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
from sft31_deterministic_attention_readout_resume_20261008 import require, read, sha, argument, header

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def expected_shapes():
    result = {}
    for mode, suffix in [('native', 1024), ('singleton', 1023)]:
        for name in ('Y', 'gQ'): result[mode + '_' + name] = ('BF16', [1, 4, 1024, 512])
        for name in ('gK_partial_F32', 'gV_partial_F32'): result[mode + '_' + name] = ('F32', [1, 1, 1024, 512])
        for name in ('output', 'incoming'): result[mode + '_SDPA_' + name + '_F32'] = ('F32', [1, 4, suffix, 512])
    for name in ('explicit_uncentered_gQ', 'preproduct_centered_gQ'): result[name] = ('BF16', [1, 4, 3, 512])
    for name in ('explicit_uncentered_gQ_F32', 'preproduct_centered_gQ_F32'): result[name] = ('F32', [1, 4, 3, 512])
    for name in ('common_probability_F32', 'uncentered_dS_F32', 'centered_dS_F32', 'centered_dP_F32', 'uncentered_dP_F32'):
        result[name] = ('F32', [1, 4, 3, 1024])
    result['pivot_indices_I64'] = ('I64', [1, 4, 3])
    return result


def proof(path):
    import numpy as np
    entries, base = header(path)
    expected = expected_shapes()
    require(set(entries) == set(expected), 'Full proof tensor set differs')
    result, intervals = {}, []
    for name, (dtype, shape) in expected.items():
        entry = entries[name]; left, right = entry['data_offsets']
        width = {'BF16': 2, 'F32': 4, 'I64': 8}[dtype]
        require(entry['dtype'] == dtype and entry['shape'] == shape and type(left) is type(right) is int
            and 0 <= left < right and right - left == math.prod(shape) * width, 'Proof tensor contract differs: ' + name)
        intervals.append((left, right))
        data_type = {'BF16': '<u2', 'F32': '<f4', 'I64': '<i8'}[dtype]
        array = np.memmap(path, mode='r', dtype=data_type, offset=base + left, shape=shape)
        if dtype == 'BF16': require(not bool(np.any((array & 0x7f80) == 0x7f80)), 'BF16 nonfinite: ' + name)
        else: require(bool(np.isfinite(array).all()), 'F32/I64 nonfinite: ' + name)
        result[name] = {'array': array, 'dtype': dtype, 'shape': shape,
            'bytes_sha256': hashlib.sha256(memoryview(array)).hexdigest(), 'finite': True}
    ordered = sorted(intervals)
    require(ordered[0][0] == 0 and all(a[1] == b[0] for a, b in zip(ordered, ordered[1:]))
        and base + ordered[-1][1] == Path(path).stat().st_size, 'Exact proof interval coverage differs')
    return result


def admission(path, prespec):
    path = Path(path).resolve()
    job, launch, receipt = [read(path / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    require(sha(path / 'job.json') == launch['job_sha256'], 'Manifest changed after launch')
    require(job['kind'] == 'diagnostic' and job['gpus'] == launch['gpus'] == receipt['gpus'] == [3]
        and job['cpu_threads'] == job['worker_threads'] == 2 and job['max_ram_gib'] == 8
        and job['timeout_seconds'] == 180 and job['max_gpu_memory_mib'] == {'3': 4096}
        and job['diagnostic_timing'] is True, 'Frozen diagnostic lease/resources differ')
    command = job['command']; entry = str(HERE / 'sft31_pivot_gq_gang_operation_resume_20261008.py')
    require(len(command) == 7 and command[0] == str(ROOT / 'benchmarks/.venv/bin/python')
        and command[1] == entry and command[-1] == '--run' and argument(command, '--output') == '{output}', 'Worker CLI differs')
    require([s.replace('{output}', str(path / 'worker')) for s in command] == launch['command'] == receipt['command'],
        'Expanded executed argv differs')
    require(job['source_sha256'] == launch['source_sha256'], 'Launched source closure differs')
    for name, expected in job['source_sha256'].items(): require(sha(path / 'sources' / expected) == expected, 'Archived source differs: ' + name)
    operation_path = argument(command, '--plan'); digest = job['source_sha256'][operation_path]
    plan = read(path / 'sources' / digest)
    require(plan['dispatch_allowed'] is True and plan['preparation'] == prespec['operation_preparation']
        and plan['preparation_sha256'] == prespec['operation_preparation_sha256'], 'GPU root admission/preparation differs')
    require(sha(plan['preparation']) == prespec['operation_preparation_sha256'], 'Frozen operation preparation changed')
    original = read(plan['preparation'])
    for key in ('schema', 'case', 'target', 'budget', 'cohort', 'policy', 'probability_contract',
            'fixture_sha256', 'reference_sha256', 'qualification_scope'):
        require(plan[key] == original[key], 'Prospective operation contract differs: ' + key)
    require(all(plan['source_sha256'].get(name) == expected for name, expected in original['source_sha256'].items())
        and all(job['source_sha256'].get(name) == expected for name, expected in plan['source_sha256'].items()), 'Source superset replaced/omitted a pin')
    require(receipt['reason'] == 'completed' and receipt['exit_code'] == 0 and receipt['timed_out'] is False
        and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 180, 'GPU cost/completion gate failed')
    require(launch['environment']['CUDA_VISIBLE_DEVICES'] == plan['target']['UUID']
        and launch['environment']['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8', 'Actual UUID/deterministic environment differs')
    worker = path / 'worker'; require(sha(worker / 'executed-plan.json') == digest, 'Executed plan differs')
    runtime = read(worker / 'pivot-gang.json')
    require(runtime['schema'] == 'sft31_pivot_gQ_gang_operation_result_v1' and runtime['status'] == 'completed'
        and runtime['plan_sha256'] == digest and runtime['worker_sha256'] == plan['source_sha256'][entry]
        and runtime['target'] == plan['target'] and runtime['cohort'] == plan['cohort']
        and runtime['probability_contract'] == plan['probability_contract'] and runtime['flags_restored'] is True
        and runtime['CPU_affinity'] == launch['cores'] and len(runtime['CPU_affinity']) == 2
        and len(runtime['inherited_leases']) == 2 and runtime['full_VJP_qualified'] is False
        and runtime['training_quality'] == 'UNMEASURED' and runtime['promotion'] is False
        and runtime['performance_comparison'] is False, 'Source/runtime/scope witness differs')
    require(runtime['wall_seconds'] <= 170 and runtime['peak_RSS_bytes'] <= 8 * 2 ** 30
        and 0 < runtime['max_allocator_reserved_bytes'] <= 3.5 * 2 ** 30, 'Worker resource gate failed')
    require(set(runtime['source_snapshots']) == set(plan['source_sha256']), 'Worker source snapshot closure differs')
    for name, expected in plan['source_sha256'].items():
        snapshot = runtime['source_snapshots'][name]; target = Path(snapshot['snapshot']).resolve()
        require(target.is_relative_to(worker.resolve()) and snapshot['sha256'] == expected and sha(target) == expected, 'Worker source snapshot changed')
    for inventory in ('fixture_sha256', 'reference_sha256'):
        for name, expected in plan[inventory].items(): require(sha(name) == expected, 'Original represented input/reference changed')
    return path, plan, runtime, receipt


def fixed_metrics(reference, actual, policy, heads, rows):
    import numpy as np
    from sft31_sdpa_fp64_reference_v1 import rounding
    rounded, bits, spacing = rounding(reference)
    delta = np.abs(actual - reference)
    budget = policy['bf16_ulp_multiplier'] * spacing + policy['global_rms_allowance'] * policy['global_RMS_anchor']
    failed = delta > budget
    row_rms = np.sqrt(np.mean(reference ** 2, axis=-1))
    row_error = np.sqrt(np.mean((actual - reference) ** 2, axis=-1))
    row_failed = row_error > policy['row_rmse_multiplier'] * row_rms
    outliers = [{'head': heads[h], 'token': rows[r], 'dim': int(d), 'reference': float(reference[h, r, d]),
        'actual': float(actual[h, r, d]), 'absolute_error': float(delta[h, r, d]), 'same_original_budget': float(budget[h, r, d])}
        for h, r, d in np.argwhere(failed)]
    return {'element_budget_pass': not bool(failed.any()), 'row_budget_pass': not bool(row_failed.any()),
        'element_violations': int(failed.sum()), 'row_violations': int(row_failed.sum()),
        'original_global_RMS_anchor': policy['global_RMS_anchor'], 'subset_RMS_does_not_change_budget': True,
        'absolute_error_percentiles': dict(zip(('p50', 'p95', 'p99', 'max'), np.quantile(delta, [.5, .95, .99, 1]).tolist())),
        'all_element_violations': outliers, 'row_RMS': row_rms.tolist(), 'row_error_RMS': row_error.tolist(),
        'zero_reference_row_violations': int(np.sum(row_failed & (row_rms == 0))),
        'policy_changed': False, 'complete_VJP_qualified': False}


def analyze(job, prespec):
    import numpy as np
    from sft31_attention_tail_audit_v1 import tensor, values
    path, plan, runtime, receipt = admission(job, prespec)
    case = plan['case']; rows = plan['cohort']['query_positions']; heads = plan['cohort']['query_heads']
    with np.load(case['FP64_proof']) as cache:
        original_rows, original_heads = cache['rows'].tolist(), cache['heads'].tolist()
        all_reference = cache['reference64']
        original_rms = math.sqrt(float(np.mean(all_reference ** 2)))
        require(original_rms == plan['policy']['global_RMS_anchor'], 'Original full-cohort RMS anchor changed')
        selected_rows = [original_rows.index(row) for row in rows]
        selected_heads = [original_heads.index(head) for head in heads]
        reference = all_reference[selected_heads][:, selected_rows]
        forward_reference = cache['forward64'][selected_heads][:, selected_rows]
    require(rows == [0, 511, 1023] and heads == [8, 9, 10, 11], 'Frozen source-derived gang cohort changed')
    original_gQ = tensor(Path(case['retained_deterministic_proof']), 'gQ')[0, 8:12, :1024]
    original_Y = tensor(Path(case['retained_deterministic_proof']), 'Y')[0, :1024, 8:12].transpose(1, 0, 2)
    require([s['repeat'] for s in runtime['stages']] == [0, 1], 'Two repeated gangs are required')
    reports, previous = [], None
    for stage in runtime['stages']:
        target = Path(stage['proof']).resolve()
        require(target.is_relative_to((path / 'worker').resolve()) and sha(target) == stage['proof_sha256'], 'Proof path/hash differs')
        info = proof(target)
        require(set(stage['tensor_metadata']) == set(info) and all(stage['tensor_metadata'][name] ==
            {'shape': item['shape'], 'dtype': {'BF16': 'torch.bfloat16', 'F32': 'torch.float32', 'I64': 'torch.int64'}[item['dtype']],
             'bytes_sha256': item['bytes_sha256']} for name, item in info.items()), 'Worker tensor metadata/hash differs')
        arrays = {name: item['array'] for name, item in info.items()}
        require(np.array_equal(arrays['native_gQ'][0], original_gQ) and
            np.array_equal(arrays['native_Y'][0], original_Y) and np.array_equal(arrays['singleton_Y'][0], original_Y),
            'Original local gang forward/query gradient differed from retained')
        p = arrays['common_probability_F32']; pivots = arrays['pivot_indices_I64']
        require(np.array_equal(pivots, p.argmax(-1)) and np.all(p >= 0) and np.all(p <= 1), 'Probability/pivot contract differs')
        for index, position in enumerate(rows): require(not np.any(p[:, :, index, position + 1:]), 'Causal probability future-key leak')
        require(np.all((arrays['singleton_gQ'][:, :, 0] & 0x7fff) == 0)
            and np.all((arrays['preproduct_centered_gQ'][:, :, 0] & 0x7fff) == 0)
            and np.all(arrays['centered_dS_F32'][:, :, 0] == 0), 'Singleton semantic zero gate failed')
        assessed = {}
        for name in ('native_gQ', 'singleton_gQ', 'explicit_uncentered_gQ', 'preproduct_centered_gQ'):
            actual = values(arrays[name][0][:, rows]) if name in ('native_gQ', 'singleton_gQ') else values(arrays[name][0])
            assessed[name] = fixed_metrics(reference, actual, plan['policy'], heads, rows)
        context = {}
        for mode in ('native', 'singleton'):
            indices = rows if mode == 'native' else [r - 1 for r in rows if r > 0]
            absolute = rows if mode == 'native' else [r for r in rows if r > 0]
            y = arrays[mode + '_SDPA_output_F32'][0][:, indices].astype(np.float64)
            g = arrays[mode + '_SDPA_incoming_F32'][0][:, indices].astype(np.float64)
            go_bits = tensor(Path(case['arrays']), 'attention.gO')[0, absolute, 8:12].transpose(1, 0, 2)
            require(np.array_equal(g, values(go_bits)), 'Actual SDPA incoming values differ from represented captured gO')
            reference_y = forward_reference[:, [rows.index(r) for r in absolute]]
            context[mode] = {'absolute_rows': absolute,
                'F64_dot_of_actual_F32_saved_output_and_actual_F32_incoming': np.sum(y * g, axis=-1).tolist(),
                'F64_dot_of_ideal_F64_forward_and_same_incoming': np.sum(reference_y * g, axis=-1).tolist(),
                'actual_CUDA_delta_or_dP_observed': False,
                'scope': 'Saved F32 output/actual incoming values observed; CPU F64 dots isolate represented forward effects, not actual CUDA reduction or CUTLASS dP.'}
        repeat = None if previous is None else {name: item['bytes_sha256'] == previous[name] for name, item in info.items()}
        reports.append({'repeat': stage['repeat'], 'sampled_gQ_FP64': assessed, 'actual_saved_context_diagnostics': context,
            'same_implementation_full_proof_repeat_bytes_exact': repeat, 'pivots': pivots.tolist(),
            'probability_row_mass_F64_diagnostic': p.sum(-1, dtype=np.float64).tolist(), 'finite_full_proof': True})
        previous = {name: item['bytes_sha256'] for name, item in info.items()}
    passed = all(r['sampled_gQ_FP64']['preproduct_centered_gQ'][key] for r in reports
        for key in ('element_budget_pass', 'row_budget_pass'))
    return {'schema': 'sft31_pivot_gQ_gang_readout_v1',
        'status': 'SAMPLED_CENTERED_GQ_SCREEN_PASS_ONLY' if passed else 'SAMPLED_CENTERED_GQ_STRICT_FAILURE_RETAINED',
        'cohort': plan['cohort'], 'policy': plan['policy'], 'stages': reports, 'candidate_target_gQ_pass': passed,
        'complete_VJP_qualified': False, 'full_gK_gV_FP64_assessed': False, 'training_quality': 'UNMEASURED',
        'promotion': False, 'performance_comparison': False, 'original_failure_lineage_retained': True,
        'evidence': {'job': str(path), 'GPU_wall_seconds': receipt['wall_seconds'], 'plan_sha256': runtime['plan_sha256'], 'reader_sha256': sha(__file__)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path); parser.add_argument('--job', type=Path); parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true'); args = parser.parse_args()
    if not args.run:
        print(json.dumps({'dispatch_allowed': False, 'Torch_imported': 'torch' in sys.modules, 'arrays_read': False})); return
    require(args.plan and args.job and args.output, 'Plan/job/fresh output required')
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *unused: (_ for _ in ()).throw(RuntimeError('120-second gang readout deadline')))
    signal.setitimer(signal.ITIMER_REAL, 120)
    prespec = read(args.plan)
    require(prespec['schema'] == 'sft31_pivot_gQ_gang_CPU_readout_plan_v1' and prespec['dispatch_allowed'] is True,
        'CPU root admission required before arrays')
    require(len(os.sched_getaffinity(0)) == 2 and not args.output.exists(), 'Two inherited cores/fresh output required')
    for source, expected in prespec['source_sha256'].items(): require(sha(source) == expected, 'Readout source/policy changed')
    result = analyze(args.job, prespec)
    elapsed = time.monotonic() - began; rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    require(elapsed <= 120 and rss <= 2 * 2 ** 30 and 'torch' not in sys.modules, 'CPU/framework resource bound failed')
    result['CPU_resources'] = {'wall_seconds': elapsed, 'peak_RSS_bytes': rss, 'GPU_calls': 0, 'Torch_imported': False}
    with args.output.open('x') as stream: json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps({'status': result['status'], 'CPU_resources': result['CPU_resources']}))


if __name__ == '__main__': main()
