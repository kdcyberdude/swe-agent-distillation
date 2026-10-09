"""Default-off fixed-policy reader for the retained-context delta ablation."""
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
from sft31_pivot_gq_gang_readout_resume_20261008 import HERE, ROOT, require, read, sha, argument, header, fixed_metrics

ARMS = ('probability_raw', 'probability_singleton_semantic', 'saved_output_raw', 'saved_output_singleton_semantic')


def shapes():
    result = {'saved_output_delta_full_F32': ('F32', [1, 4, 1024]),
        'common_probability_F32': ('F32', [1, 4, 3, 1024]), 'common_dP_F32': ('F32', [1, 4, 3, 1024])}
    for name in ('probability_delta_F32', 'saved_output_delta_F32'): result[name] = ('F32', [1, 4, 3, 1])
    for arm in ARMS:
        result[arm + '_dS_F32'] = ('F32', [1, 4, 3, 1024])
        result[arm + '_gQ_F32'] = ('F32', [1, 4, 3, 512])
        result[arm + '_gQ'] = ('BF16', [1, 4, 3, 512])
    return result


def proof(path):
    import numpy as np
    entries, base = header(path); expected = shapes()
    require(set(entries) == set(expected), 'Delta proof tensor set differs')
    result, intervals = {}, []
    for name, (dtype, shape) in expected.items():
        item = entries[name]; left, right = item['data_offsets']; width = 2 if dtype == 'BF16' else 4
        require(item['dtype'] == dtype and item['shape'] == shape and type(left) is type(right) is int
            and 0 <= left < right and right - left == math.prod(shape) * width, 'Delta tensor contract differs: ' + name)
        data = np.memmap(path, mode='r', dtype='<u2' if dtype == 'BF16' else '<f4', offset=base + left, shape=shape)
        require(not bool(np.any((data & 0x7f80) == 0x7f80)) if dtype == 'BF16' else bool(np.isfinite(data).all()), 'Nonfinite: ' + name)
        result[name] = {'array': data, 'shape': shape, 'dtype': dtype, 'bytes_sha256': hashlib.sha256(memoryview(data)).hexdigest()}
        intervals.append((left, right))
    ordered = sorted(intervals)
    require(ordered[0][0] == 0 and all(a[1] == b[0] for a, b in zip(ordered, ordered[1:]))
        and base + ordered[-1][1] == Path(path).stat().st_size, 'Delta proof coverage differs')
    return result


def admission(path, prespec):
    path = Path(path).resolve(); job, launch, receipt = [read(path / n) for n in ('job.json', 'launch.json', 'receipt.json')]
    if 'actual_GPU_job' in prespec:
        actual = prespec['actual_GPU_job']
        require(str(path) == actual['path'] and sha(path / 'job.json') == actual['manifest_sha256'], 'Wrong admitted delta invocation')
    require(sha(path / 'job.json') == launch['job_sha256'] and job['source_sha256'] == launch['source_sha256'], 'GPU manifest/source changed')
    require(job['kind'] == 'diagnostic' and job['diagnostic_timing'] is True and job['gpus'] == launch['gpus'] == receipt['gpus'] == [3]
        and job['cpu_threads'] == job['worker_threads'] == 2 and job['max_ram_gib'] == 8
        and job['timeout_seconds'] == 180 and job['max_gpu_memory_mib'] == {'3': 4096}, 'Diagnostic scope/resources differ')
    entry = str(HERE / 'sft31_saved_delta_operation_resume_20261008.py'); command = job['command']
    require(len(command) == 7 and command[0] == str(ROOT / 'benchmarks/.venv/bin/python') and command[1] == entry
        and command[-1] == '--run' and argument(command, '--output') == '{output}', 'Delta worker CLI differs')
    require([s.replace('{output}', str(path / 'worker')) for s in command] == launch['command'] == receipt['command'], 'Executed argv differs')
    for name, digest in job['source_sha256'].items(): require(sha(path / 'sources' / digest) == digest, 'Archived source differs: ' + name)
    plan_path = argument(command, '--plan'); digest = job['source_sha256'][plan_path]; plan = read(path / 'sources' / digest)
    if 'actual_GPU_job' in prespec: require(plan_path == actual['admitted_plan_path'] and digest == actual['admitted_plan_sha256'], 'Wrong admitted GPUplan')
    require(plan['schema'] == 'sft31_saved_delta_operation_plan_v1' and plan['dispatch_allowed'] is True
        and plan['preparation'] == prespec['operation_preparation'] and plan['preparation_sha256'] == prespec['operation_preparation_sha256'], 'Root admission differs')
    require(sha(plan['preparation']) == prespec['operation_preparation_sha256'], 'Prospective preparation changed')
    prep = read(plan['preparation'])
    for key in ('case', 'target', 'cohort', 'policy', 'budget', 'delta_contract', 'capture_admission',
            'fixture_sha256', 'reference_sha256', 'qualification_scope', 'retained_context_runtime'):
        require(plan[key] == prep[key], 'Protected delta contract differs: ' + key)
    require(all(plan['source_sha256'].get(n) == d for n, d in prep['source_sha256'].items())
        and all(job['source_sha256'].get(n) == d for n, d in plan['source_sha256'].items()), 'Source closure omits/replaces pin')
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and receipt['timed_out'] is False
        and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 180, 'GPU receipt failed')
    require(launch['environment']['CUDA_VISIBLE_DEVICES'] == plan['target']['UUID']
        and launch['environment']['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8', 'UUID/determinism environment differs')
    worker = path / 'worker'; require(sha(worker / 'executed-plan.json') == digest, 'Executed GPUplan differs')
    runtime = read(worker / 'saved-delta.json')
    require(runtime['schema'] == 'sft31_saved_delta_operation_result_v1' and runtime['status'] == 'completed'
        and runtime['plan_sha256'] == digest and runtime['worker_sha256'] == plan['source_sha256'][entry]
        and runtime['target'] == plan['target'] and runtime['cohort'] == plan['cohort'] and runtime['delta_contract'] == plan['delta_contract']
        and runtime['CPU_affinity'] == launch['cores'] and len(runtime['CPU_affinity']) == len(runtime['inherited_leases']) == 2
        and runtime['flags_restored'] is True and runtime['new_SDPA_calls'] == 0
        and runtime['actual_native_CUDA_dP_or_delta_observed'] is False and runtime['complete_VJP_qualified'] is False
        and runtime['training_quality'] == 'UNMEASURED' and runtime['promotion'] is False and runtime['performance_comparison'] is False,
        'Source/representation/runtime/scope witness differs')
    require(runtime['wall_seconds'] <= 170 and runtime['peak_RSS_bytes'] <= 8 * 2 ** 30
        and 0 < runtime['max_allocator_reserved_bytes'] <= 3.5 * 2 ** 30, 'GPUworker cost/cap gate failed')
    require(runtime['saved_context_logical_strides'] == [2097152, 512, 2048, 1]
        and set(runtime['source_snapshots']) == set(plan['source_sha256']), 'Saved context/source closure differs')
    for n, d in plan['source_sha256'].items():
        snap = runtime['source_snapshots'][n]; q = Path(snap['snapshot']).resolve()
        require(q.is_relative_to(worker.resolve()) and snap['sha256'] == d and sha(q) == d, 'Worker snapshot changed')
    for inv in ('fixture_sha256', 'reference_sha256'):
        for n, d in plan[inv].items(): require(sha(n) == d, 'Represented fixture/reference changed')
    inherited = read(plan['capture_admission']['path'])
    require(sha(plan['capture_admission']['path']) == plan['capture_admission']['sha256']
        and inherited['schema'] == 'sft31_pivot_gQ_gang_readout_v1' and inherited['candidate_target_gQ_pass'] is True
        and inherited['complete_VJP_qualified'] is False, 'Retained saved-context admission differs')
    return path, plan, runtime, receipt


def analyze(job, prespec):
    import numpy as np
    from sft31_attention_tail_audit_v1 import tensor, values
    path, plan, runtime, receipt = admission(job, prespec)
    rows, heads = plan['cohort']['query_positions'], plan['cohort']['query_heads']
    with np.load(plan['case']['FP64_proof']) as cached:
        full = cached['reference64']; require(math.sqrt(float(np.mean(full ** 2))) == plan['policy']['global_RMS_anchor'], 'Original RMS anchor differs')
        reference = full[[cached['heads'].tolist().index(h) for h in heads]][:, [cached['rows'].tolist().index(r) for r in rows]]
    previous_control = tensor(Path(plan['case']['context_proof']), 'explicit_uncentered_gQ')
    # tensor() exposes represented bytes as uint16 for BF16; F32 has a separate mapped contract.
    from sft31_pivot_gq_gang_readout_resume_20261008 import proof as gang_proof
    source = gang_proof(Path(plan['case']['context_proof']))
    require([s['repeat'] for s in runtime['stages']] == [0, 1], 'Two repeats required')
    stages, previous = [], None
    for stage in runtime['stages']:
        q = Path(stage['proof']).resolve(); require(q.is_relative_to((path / 'worker').resolve()) and sha(q) == stage['proof_sha256'], 'Output proof differs')
        mapped = proof(q); arrays = {n: v['array'] for n, v in mapped.items()}
        require(set(stage['tensor_metadata']) == set(mapped) and all(stage['tensor_metadata'][n] ==
            {'shape': v['shape'], 'dtype': 'torch.bfloat16' if v['dtype'] == 'BF16' else 'torch.float32', 'bytes_sha256': v['bytes_sha256']}
            for n, v in mapped.items()), 'Runtime output payload metadata differs')
        require(np.array_equal(arrays['probability_raw_gQ'], previous_control)
            and np.array_equal(arrays['common_probability_F32'], source['common_probability_F32']['array'])
            and np.array_equal(arrays['common_dP_F32'], source['uncentered_dP_F32']['array']), 'Inherited common-P/dP/control changed')
        for arm in ('probability', 'saved_output'):
            require(np.all(arrays[arm + '_singleton_semantic_dS_F32'][:, :, 0] == 0)
                and np.all((arrays[arm + '_singleton_semantic_gQ'][:, :, 0] & 0x7fff) == 0), 'Singleton dS geometry gate failed')
        metrics = {arm: fixed_metrics(reference, values(arrays[arm + '_gQ'][0]), plan['policy'], heads, rows) for arm in ARMS}
        stages.append({'repeat': stage['repeat'], 'sampled_gQ_FP64': metrics,
            'probability_delta_F32': arrays['probability_delta_F32'][..., 0].tolist(),
            'saved_output_delta_F32': arrays['saved_output_delta_F32'][..., 0].tolist(),
            'saved_minus_probability_delta_F64_diagnostic': (arrays['saved_output_delta_F32'].astype(np.float64)
                - arrays['probability_delta_F32'].astype(np.float64))[..., 0].tolist(),
            'same_implementation_full_proof_repeat_bytes_exact': None if previous is None else {n: v['bytes_sha256'] == previous[n] for n, v in mapped.items()}})
        previous = {n: v['bytes_sha256'] for n, v in mapped.items()}
    passed = all(s['sampled_gQ_FP64']['saved_output_singleton_semantic'][k] for s in stages for k in ('element_budget_pass', 'row_budget_pass'))
    return {'schema': 'sft31_saved_delta_readout_v1', 'status': 'SAVED_DELTA_SAMPLED_GQ_PASS_ONLY' if passed else 'SAVED_DELTA_SAMPLED_STRICT_FAILURE_RETAINED',
        'stages': stages, 'cohort': plan['cohort'], 'policy': plan['policy'], 'saved_delta_semantic_target_pass': passed,
        'actual_native_CUDA_dP_or_delta_observed': False, 'native_failure_cause_proven': False,
        'complete_VJP_qualified': False, 'training_quality': 'UNMEASURED', 'promotion': False, 'performance_comparison': False,
        'original_and_gang_failure_lineage_retained': True,
        'evidence': {'job': str(path), 'GPU_wall_seconds': receipt['wall_seconds'], 'GPUplan_sha256': runtime['plan_sha256'], 'reader_sha256': sha(__file__)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path); parser.add_argument('--job', type=Path); parser.add_argument('--output', type=Path); parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run: print(json.dumps({'dispatch_allowed': False, 'Torch_imported': 'torch' in sys.modules, 'arrays_read': False})); return
    require(args.plan and args.job and args.output and not args.output.exists() and len(os.sched_getaffinity(0)) == 2, 'Admitted input/fresh output/two cores required')
    began = time.monotonic(); signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(RuntimeError('CPU120s'))); signal.alarm(120)
    prespec = read(args.plan); require(prespec['dispatch_allowed'] is True and prespec['schema'] == 'sft31_saved_delta_CPU_readout_plan_v1', 'CPU root admission required')
    for n, d in prespec['source_sha256'].items(): require(sha(n) == d, 'CPU reader/policy source changed')
    result = analyze(args.job, prespec)
    cost = {'wall_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'GPU_calls': 0, 'Torch_imported': 'torch' in sys.modules}
    require(cost['wall_seconds'] <= 120 and cost['peak_RSS_bytes'] <= 2 * 2 ** 30 and not cost['Torch_imported'], 'CPU cost/framework cap failed')
    result['CPU_resources'] = cost
    with args.output.open('x') as f: json.dump(result, f, indent=2, allow_nan=False); f.write('\n')
    signal.alarm(0); print(json.dumps({'status': result['status'], 'CPU_resources': cost}))


if __name__ == '__main__': main()
