"""Default-off CPU receipt, byte-repeatability and original FP64-gate readout.

NumPy and the unchanged numerical helpers are loaded only after --run.
No Torch, models, GPU calls, training qualification or performance promotion.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import struct
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
TENSORS = ('Y', 'gQ', 'gK', 'gV')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def argument(command, flag):
    require(command.count(flag) == 1, 'Missing or duplicated argument: ' + flag)
    index = command.index(flag)
    require(index + 1 < len(command), 'Missing argument value: ' + flag)
    return command[index + 1]


def header(path):
    with Path(path).open('rb') as stream:
        prefix = stream.read(8)
        require(len(prefix) == 8, 'Truncated safetensor prefix')
        length = struct.unpack('<Q', prefix)[0]
        require(0 < length <= 1 << 20, 'Safetensor header exceeds bound')
        data = stream.read(length)
        require(len(data) == length, 'Truncated safetensor header')
    result = json.loads(data)
    require(isinstance(result, dict), 'Safetensor header is not an object')
    return result, 8 + length


def shapes(tokens):
    return {'Y': [1, tokens, 32, 512], 'gQ': [1, 32, tokens, 512],
        'gK': [1, 4, tokens, 512], 'gV': [1, 4, tokens, 512]}


def proof_info(path, tokens):
    import numpy as np
    entries, base = header(path)
    require(set(entries) == set(TENSORS), 'Unexpected proof tensor set')
    intervals, result = [], {}
    with Path(path).open('rb') as stream:
        for name in TENSORS:
            entry = entries[name]
            require(entry['dtype'] == 'BF16' and entry['shape'] == shapes(tokens)[name],
                'Original result shape/dtype differs: ' + name)
            left, right = entry['data_offsets']
            require(type(left) is int and type(right) is int and 0 <= left < right
                and right - left == math.prod(entry['shape']) * 2, 'Invalid tensor byte interval')
            intervals.append((left, right))
            stream.seek(base + left)
            digest, remaining = hashlib.sha256(), right - left
            while remaining:
                block = stream.read(min(1 << 20, remaining))
                require(len(block) == min(1 << 20, remaining), 'Truncated tensor data')
                digest.update(block)
                bits = np.frombuffer(block, dtype='<u2')
                require(not bool(np.any((bits & 0x7f80) == 0x7f80)), 'Nonfinite BF16 proof: ' + name)
                remaining -= len(block)
            result[name] = {'shape': entry['shape'], 'dtype': entry['dtype'],
                'data_start': base + left, 'bytes': right - left, 'bytes_sha256': digest.hexdigest(), 'finite': True}
    ordered = sorted(intervals)
    require(ordered[0][0] == 0 and all(a[1] == b[0] for a, b in zip(ordered, ordered[1:]))
        and base + ordered[-1][1] == Path(path).stat().st_size, 'Proof intervals do not cover exact file')
    return result


def compare_proofs(left_path, left, right_path, right):
    import numpy as np
    result = {}
    with Path(left_path).open('rb') as a, Path(right_path).open('rb') as b:
        for name in TENSORS:
            require(left[name]['shape'] == right[name]['shape'] and left[name]['bytes'] == right[name]['bytes'],
                'Repeat tensor contract differs')
            a.seek(left[name]['data_start']); b.seek(right[name]['data_start'])
            remaining, unequal, byte_equal = left[name]['bytes'], 0, True
            while remaining:
                size = min(1 << 20, remaining)
                av, bv = a.read(size), b.read(size)
                require(len(av) == len(bv) == size, 'Truncated repeat proof')
                byte_equal &= av == bv
                if av != bv:
                    unequal += int(np.count_nonzero(np.frombuffer(av, dtype='<u2') != np.frombuffer(bv, dtype='<u2')))
                remaining -= size
            require(byte_equal == (unequal == 0), 'Internal byte-count disagreement')
            result[name] = {'bytes_exact': byte_equal, 'unequal_BF16_elements': unequal,
                'left_bytes_sha256': left[name]['bytes_sha256'], 'right_bytes_sha256': right[name]['bytes_sha256'],
                'accuracy_or_quality_gate': False}
    return result


def kernels(path, tokens):
    require(Path(path).stat().st_size <= 8 * 2 ** 20, 'Raw trace exceeds bounded decode size')
    events = read(path)['traceEvents']
    backward = [event for event in events if event.get('cat') == 'kernel'
        and 'fmha_cutlassB_f32_' in event.get('name', '')]
    grids = sorted({tuple(event['args']['grid']) for event in backward})
    require(grids == [(1, 4, 1)] and len(backward) == 8 * ((tokens + 1023) // 1024),
        'Actual raw backward grids/count do not establish one key split')
    return {'actual_grids': [list(grid) for grid in grids], 'backward_count': len(backward),
        'actual_names': sorted({event['name'] for event in backward}), 'num_splits_key': 1,
        'source': 'Pinned kernel_backward.h getBlocksGrid=(num_splits_key,num_heads,num_batches)',
        'FunctionEvent_decoding': False}


def admission(job_path, reader_plan):
    path = Path(job_path).resolve()
    manifest_path = Path(reader_plan['expected_manifest'])
    require(sha(manifest_path) == reader_plan['expected_manifest_sha256'], 'Prespecified manifest changed')
    expected = read(manifest_path)
    job, launch, receipt = [read(path / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    require(sha(path / 'job.json') == launch['job_sha256'], 'Job changed after launch')
    for key in ('label', 'command', 'gpus', 'cpu_threads', 'worker_threads', 'max_ram_gib',
            'max_gpu_memory_mib', 'timeout_seconds', 'source_sha256'):
        require(job[key] == expected[key], 'Actual job differs from sealed manifest: ' + key)
    require(job['gpus'] == launch['gpus'] == receipt['gpus'] == [3], 'Only leased physical GPU3 may execute')
    require(job['source_sha256'] == launch['source_sha256'], 'Launched source closure changed')
    for name, digest in job['source_sha256'].items():
        require(sha(path / 'sources' / digest) == digest, 'Archived source differs: ' + name)
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed'
        and receipt['timed_out'] is False and not receipt.get('resource_violation'), 'Component did not complete cleanly')
    require(0 < receipt['wall_seconds'] <= 120 == job['timeout_seconds'], 'Frozen component120s cost gate failed')
    command = job['command']
    entry = str(HERE / 'sft31_deterministic_attention_resume_20261008.py')
    require(len(command) == 7 and command[1] == entry and command[-1] == '--run'
        and argument(command, '--output') == '{output}', 'Actual worker CLI differs')
    actual = [value.replace('{output}', str(path / 'worker')) for value in command]
    require(actual == launch['command'] == receipt['command'], 'Actual executed argv differs')
    plan_path = argument(command, '--plan')
    plan_digest = job['source_sha256'][plan_path]
    require(plan_digest == reader_plan['expected_operation_plan_sha256'], 'Executed operation plan changed')
    plan = read(path / 'sources' / plan_digest)
    require(plan['dispatch_allowed'] is True, 'Operation was not admitted')
    baseline_path = Path(reader_plan['operation_preparation_plan'])
    require(sha(baseline_path) == reader_plan['operation_preparation_plan_sha256'], 'Preparation source changed')
    baseline = read(baseline_path)
    for key, value in baseline.items():
        if key not in ('dispatch_allowed', 'source_sha256'):
            require(plan[key] == value, 'Original operation contract changed: ' + key)
    require(all(plan['source_sha256'].get(name) == value for name, value in baseline['source_sha256'].items()),
        'Original operation source pins changed')
    require(plan['sequence'] == ['deterministic', 'deterministic']
        and plan['budget']['CPU_threads'] == 2 and plan['budget']['host_RAM_GiB'] == 4
        and plan['budget']['GPU_NVML_added_GiB'] == 8 and plan['budget']['wall_seconds'] == 120,
        'Original repeats/resource contract changed')
    worker = path / 'worker'
    require(sha(worker / 'executed-plan.json') == plan_digest, 'Worker executed-plan copy differs')
    result = read(worker / 'deterministic-attention.json')
    require(result['schema'] == 'sft31_deterministic_attention_operation_result_resume_20261008_v1'
        and result['status'] == 'completed' and result['plan_sha256'] == plan_digest
        and result['preparation_sha256'] == plan['preparation_sha256']
        and result['flags_restored'] is True and result['physical_GPU'] == 3
        and result['CUDA_visible_UUID'] == plan['budget']['UUID']
        and len(result['CPU_affinity']) == 2 and result['training_quality'] == 'UNMEASURED'
        and result['numerical_promotion'] is False and result['original_full_gradient_gate_changed'] is False,
        'Runtime/source/determinism/qualification witness differs')
    require(0 < result['wall_seconds'] <= 110 and result['peak_RSS_bytes'] <= 4 * 2 ** 30
        and 0 < result['max_allocator_allocated_bytes'] <= result['max_allocator_reserved_bytes'] <= 7 * 2 ** 30,
        'Worker CPU/deadline/allocator bound failed')
    require(set(result['source_snapshots']) == set(plan['source_sha256']), 'Worker source snapshot closure differs')
    for name, digest in plan['source_sha256'].items():
        snapshot = result['source_snapshots'][name]
        target = Path(snapshot['snapshot']).resolve()
        require(target.is_relative_to(worker.resolve()) and snapshot['sha256'] == digest and sha(target) == digest,
            'Worker source snapshot differs: ' + name)
    require([case['rank'] for case in result['cases']] == [2, 3], 'Actual case schedule differs')
    return path, plan, result, receipt


def assess(path, case, policy):
    import numpy as np
    from sft31_attention_tail_audit_v1 import tensor, values
    from sft31_sdpa_fp64_reference_v1 import metrics
    require(sha(case['FP64_proof']) == case['FP64_proof_sha256'], 'Same-input FP64 proof changed')
    with np.load(case['FP64_proof']) as proof:
        reference, rows, heads = proof['reference64'], proof['rows'].tolist(), proof['heads'].tolist()
    require(rows == case['fixed_reference_rows'] and heads == case['reference_heads'], 'Original reference rows/heads changed')
    raw = tensor(Path(path), 'gQ')[0][:, rows][heads]
    result, failures, row_failures = metrics(reference, values(raw), rows, heads, policy)
    result.update(sampled_zero_reference_row_failures=int(np.sum(row_failures & (np.linalg.norm(reference, axis=-1) == 0))),
        strict_failure_preserved=bool(failures.any() or row_failures.any()), policy_changed=False,
        full_gK_gV_accuracy_assessed=False)
    return result


def analyze(job_path, reader_plan):
    require(sha(Path(__file__)) == reader_plan['reader_sha256'], 'Reader source changed before assessment')
    for name, digest in reader_plan['numerical_source_sha256'].items():
        require(sha(name) == digest, 'Original numerical helper changed: ' + name)
    path, plan, runtime, receipt = admission(job_path, reader_plan)
    prior_path = Path(reader_plan['retained_replay_readout'])
    require(sha(prior_path) == reader_plan['retained_replay_readout_sha256'], 'Retained original readout changed')
    prior = read(prior_path)
    cases = []
    for declared, observed in zip(plan['cases'], runtime['cases']):
        require(observed['rank'] == declared['rank'] and observed['tokens'] == declared['tokens']
            and observed['original_operand_layouts'] == declared['actual_operand_layouts'], 'Actual case/layout differs')
        require(sha(declared['arrays']) == plan['fixture_sha256'][declared['arrays']], 'Original represented QKV/gO fixture changed')
        require(sha(declared['metadata']) == plan['source_sha256'][declared['metadata']], 'Original metadata changed')
        metadata = read(declared['metadata'])
        require(metadata['configuration'] == declared['actual_configuration']
            and metadata['configuration']['window'] is None and metadata['configuration']['scaling'] == 1.
            and metadata['configuration']['groups'] == 8
            and {key: metadata['layouts']['attention.' + key] for key in ('Q', 'K', 'V', 'gO')} == declared['actual_operand_layouts'],
            'Actual global mask/scale/GQA/stride contract changed')
        retained_path = Path(declared['retained_deterministic_proof'])
        require(sha(retained_path) == declared['retained_deterministic_proof_sha256'], 'Retained deterministic proof changed')
        retained_info = proof_info(retained_path, declared['tokens'])
        retained_accuracy = assess(retained_path, declared, plan['policy'])
        prior_case = next(case for case in prior['cases'] if case['rank'] == declared['rank'])
        prior_metrics = prior_case['stages'][2]['sampled_FP64']
        for key in ('element_budget_pass', 'row_budget_pass', 'element_violations', 'row_violations', 'significant_error_count'):
            require(retained_accuracy[key] == prior_metrics[key], 'Retained original strict verdict/count changed: ' + key)
        require([stage['index'] for stage in observed['stages']] == [0, 1], 'Exactly two deterministic repeats are required')
        stages, proofs, infos = [], [], []
        for stage in observed['stages']:
            require(stage['mode'] == 'deterministic' and stage['deterministic_algorithms'] is True
                and stage['warn_only'] is False and stage['performance_comparison'] is False,
                'Actual strict deterministic mode differs')
            proof = Path(stage['proof']).resolve()
            require(proof.is_relative_to((path / 'worker').resolve()) and sha(proof) == stage['proof_sha256'], 'New proof path/hash differs')
            info = proof_info(proof, declared['tokens'])
            require({key: info[key]['bytes_sha256'] for key in TENSORS} == stage['tensor_bytes_sha256'], 'Worker per-tensor hashes differ')
            accuracy = assess(proof, declared, plan['policy'])
            require(all(accuracy[key] == stage['sampled_FP64'][key] for key in
                ('element_budget_pass', 'row_budget_pass', 'element_violations', 'row_violations', 'significant_error_count',
                 'sampled_zero_reference_row_failures', 'strict_failure_preserved', 'policy_changed', 'full_gK_gV_accuracy_assessed')),
                'Independent original strict FP64 assessment differs from worker')
            raw_kernel = None
            if stage['index'] == 0:
                trace = Path(stage['trace']).resolve()
                require(trace.is_relative_to((path / 'worker').resolve()) and sha(trace) == stage['trace_sha256'], 'Raw trace path/hash differs')
                raw_kernel = kernels(trace, declared['tokens'])
                require(raw_kernel['num_splits_key'] == stage['kernel_provenance']['num_splits_key_from_actual_grid_and_pinned_source'],
                    'Actual raw-grid provenance differs')
            stages.append({'index': stage['index'], 'proof_sha256': stage['proof_sha256'],
                'finite_tensor_metadata': info, 'actual_kernel_provenance': raw_kernel,
                'original_strict_FP64': accuracy,
                'versus_retained_deterministic': compare_proofs(proof, info, retained_path, retained_info),
                'largest32_disagreement_rows_worker_diagnostic': stage['largest32_complete_array_disagreement_rows'],
                'outlier_scope': 'Fixed same-input FP64 rows only; whole-array disagreement rows outside them require new prospective references.'})
            proofs.append(proof); infos.append(info)
        pair = compare_proofs(proofs[0], infos[0], proofs[1], infos[1])
        require(all(pair[key]['unequal_BF16_elements'] == observed['stages'][1]['versus_first_deterministic'][key]['raw_unequal_elements']
            for key in TENSORS), 'Worker repeatability difference counts disagree')
        repeated = all(value['bytes_exact'] for value in pair.values())
        require(repeated == observed['same_implementation_repeatability'], 'Worker repeatability verdict differs')
        cases.append({'rank': declared['rank'], 'tokens': declared['tokens'], 'two_new_repeats': pair,
            'repeatability_pass': repeated, 'retained_stage2_original_strict_FP64': retained_accuracy,
            'retained_original_failure_verdicts': prior_metrics, 'stages': stages})
    repeated = all(case['repeatability_pass'] for case in cases)
    require(repeated == runtime['repeatability_pass'], 'Combined repeatability verdict differs')
    return {'schema': 'sft31_deterministic_attention_independent_readout_resume_20261008_v1',
        'status': 'COMPLETE_REPEATABILITY_AND_ORIGINAL_STRICT_FP64_DIAGNOSTIC', 'job': str(path),
        'cases': cases, 'same_implementation_repeatability_pass': repeated,
        'all_new_vs_retained_stage2_bytes_exact': all(value['bytes_exact'] for case in cases for stage in case['stages']
            for value in stage['versus_retained_deterministic'].values()),
        'cost_gate_passed': True, 'queue_wall_seconds': receipt['wall_seconds'],
        'runtime_wall_seconds': runtime['wall_seconds'], 'original_strict_failure_verdicts_preserved': True,
        'numerical_promotion': False, 'training_quality': 'UNMEASURED', 'admitted_performance_evidence': False,
        'original_full_gradient_gate_changed': False, 'automatic_promotion': False,
        'evidence_sha256': {str(row): sha(row) for row in [path / 'job.json', path / 'launch.json', path / 'receipt.json',
            path / 'worker/deterministic-attention.json', path / 'worker/executed-plan.json', prior_path]},
        'limits': ['Actual layer5 global windowNone/scale1/GQA8 only; no local1024-window qualification.',
            'The original attention8 path already uses FP32 SDPA internals and original BF16 cast boundaries.',
            'Exact bytes diagnose repeatability; they do not establish numerical accuracy or training quality.',
            'Only fixed sampled dQ has retained same-input FP64 gates; full dK/dV accuracy remains unassessed.',
            'Old strict zero-row/cancellation failures remain failures; no tolerance changes.',
            'Current layer11 gY is earliest sampled divergent boundary, not a first global operator.',
            'Standalone operation excludes whole-model scheduling/memory and does not repair the failed GPU-layout quality trial.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--job', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'dispatch_allowed': False, 'framework_imports': 0, 'GPU_calls': 0, 'output_written': False}))
        return
    require(args.plan and args.job and args.output, 'Declare reader plan, completed job and fresh output')
    require(not args.output.exists(), 'Output must be fresh')
    plan = read(args.plan)
    require(plan['schema'] == 'sft31_deterministic_attention_readout_preparation_resume_20261008_v1', 'Wrong reader plan')
    require(sorted(os.sched_getaffinity(0)) == [38, 39], 'Reader is bounded to cores38/39')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    begin, stop = time.monotonic(), threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic() - begin > 110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 2 * 2 ** 30:
                os._exit(86)
    watcher = threading.Thread(target=guard, daemon=True)
    watcher.start()
    result = analyze(args.job, plan)
    result['reader_plan_sha256'] = sha(args.plan)
    result['CPU_resources'] = {'CPU_affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - begin,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'RAM_cap_GiB': 2, 'worker_deadline_seconds': 110, 'Torch_imported': 'torch' in sys.modules, 'GPU_calls': 0}
    require(not result['CPU_resources']['Torch_imported'], 'Tensor framework imported into CPU reader')
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    stop.set(); watcher.join(timeout=1)
    print(json.dumps({'output': str(args.output), 'repeatability_pass': result['same_implementation_repeatability_pass'],
        'numerical_promotion': False, 'CPU_resources': result['CPU_resources']}))


if __name__ == '__main__':
    main()
