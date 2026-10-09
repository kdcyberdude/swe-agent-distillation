"""Default-off independent CPU singleton hypothesis readout, not full VJP admission."""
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
TENSORS = ('Y', 'gQ', 'gK', 'gV')
SEQUENCE = ['native', 'native', 'singleton', 'singleton']
from sft31_deterministic_attention_readout_resume_20261008 import (
    require, read, sha, argument, header, proof_info, compare_proofs)


def admission(job_path, prespec):
    path = Path(job_path).resolve()
    job, launch, receipt = [read(path / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    require(sha(path / 'job.json') == launch['job_sha256'], 'Actual manifest differs at launch')
    for key in ('gpus', 'command', 'source_sha256'):
        require(job[key] == launch[key], 'Launched source/argv/lease differs: ' + key)
    require(job['gpus'] == receipt['gpus'] and len(job['gpus']) == 1, 'Single physical training card required')
    physical = job['gpus'][0]
    declaration = prespec['devices'][str(physical)]
    require(path == Path(declaration['job']).resolve() and job['label'] == declaration['label']
        and sha(path / 'job.json') == declaration['manifest_sha256'], 'Actual admitted v3 job/manifest identity differs')

    prep_path = Path(declaration['preparation'])
    require(sha(prep_path) == declaration['preparation_sha256'], 'Frozen architecture preparation changed')
    preparation = read(prep_path)
    target = preparation['target']
    require(target['physical_GPU'] == physical and target['CUDA_device'] == 0, 'Target identity differs')
    require(job['kind'] == 'diagnostic' and job['cpu_threads'] == job['worker_threads'] == 2
        and job['max_ram_gib'] == 8 and job['timeout_seconds'] == 180
        and job['max_gpu_memory_mib'] == {str(physical): 4096}, 'Frozen bounded operation resources differ')
    command = job['command']
    require(len(command) == 7 and command[0] == str(ROOT / 'benchmarks/.venv/bin/python')
        and command[1] == str(HERE / 'sft31_causal_singleton_operation_v2_resume_20261008.py')
        and command[-1] == '--run' and argument(command, '--output') == '{output}', 'Actual worker argv differs')
    expanded = [value.replace('{output}', str(path / 'worker')) for value in command]
    require(expanded == launch['command'] == receipt['command'], 'Receipt executed argv differs')
    plan_path = argument(command, '--plan')
    require(plan_path in job['source_sha256'], 'Executed operation plan was not archived')
    digest = job['source_sha256'][plan_path]
    require(plan_path == declaration['operation_plan'] and digest == declaration['operation_plan_sha256'], 'Actual v3 operation plan identity differs')
    for name, expected in job['source_sha256'].items():
        require(sha(path / 'sources' / expected) == expected, 'Archived source differs: ' + name)
    plan = read(path / 'sources' / digest)
    require(plan['dispatch_allowed'] is True and plan['preparation'] == str(prep_path)
        and plan['preparation_sha256'] == declaration['preparation_sha256'], 'Operation root admission differs')
    for key in ('schema', 'target', 'cases', 'sequence', 'policy', 'budget', 'fixture_sha256',
            'reference_sha256', 'native_strict_failures_preserved', 'qualification_scope',
            'prospective_policy', 'source_fork', 'forward_contract_policy'):
        require(plan[key] == preparation[key], 'Protected original operation contract differs: ' + key)
    require(plan['sequence'] == SEQUENCE and plan['policy'] == prespec['policy'], 'Prospective gates/repeats changed')
    require(all(plan['source_sha256'].get(name) == expected for name, expected in preparation['source_sha256'].items()),
        'Root source superset replaced a source pin')
    require(all(job['source_sha256'].get(name) == expected for name, expected in plan['source_sha256'].items()),
        'Manifest omitted/replaced operation source closure')
    require(receipt['reason'] == 'completed' and receipt['exit_code'] == 0 and receipt['timed_out'] is False
        and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 180, 'Operation cost/completion failed')
    require(launch['environment']['CUDA_VISIBLE_DEVICES'] == target['UUID']
        and launch['environment']['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8', 'Visible UUID/deterministic BLAS environment differs')
    worker = path / 'worker'
    require(sha(worker / 'executed-plan.json') == digest, 'Worker executed a different plan')
    runtime = read(worker / 'singleton-attention.json')
    require(runtime['schema'] == 'sft31_causal_singleton_operation_result_v2'
        and runtime['status'] == 'completed' and runtime['plan_sha256'] == digest
        and runtime['worker_sha256'] == plan['source_sha256'][command[1]]
        and runtime['target'] == target and runtime['actual_UUID'] == target['UUID']
        and runtime['GPU_capability'] == target['GPU_capability']
        and runtime['CPU_affinity'] == launch['cores'] and len(runtime['CPU_affinity']) == 2
        and len(runtime['inherited_leases']) == 2 and runtime['flags_restored'] is True,
        'Actual identity/source/lease/restore witness differs')
    require(runtime['training_quality'] == 'UNMEASURED' and runtime['promotion'] is False
        and runtime['complete_VJP_qualified'] is False and runtime['full_gK_gV_FP64_assessed'] is False
        and runtime['original_full_gradient_gate_changed'] is False
        and runtime['native_strict_failures_preserved'] is True and runtime['performance_comparison'] is False,
        'Hypothesis scope was broadened')
    require(0 < runtime['wall_seconds'] <= 170 and runtime['peak_RSS_bytes'] <= 8 * 2 ** 30
        and 0 < runtime['max_allocator_allocated_bytes'] <= runtime['max_allocator_reserved_bytes'] <= 3.5 * 2 ** 30,
        'Actual worker resource cap differs')
    require(set(runtime['source_snapshots']) == set(plan['source_sha256']), 'Worker source snapshot closure differs')
    for name, expected in plan['source_sha256'].items():
        snap = runtime['source_snapshots'][name]
        snapshot = Path(snap['snapshot']).resolve()
        require(snapshot.is_relative_to(worker.resolve()) and snap['sha256'] == expected and sha(snapshot) == expected,
            'Worker source snapshot differs: ' + name)
    require([c['rank'] for c in runtime['cases']] == [2, 3], 'Actual retained case order differs')
    return path, plan, runtime, receipt


def accuracy(path, case, policy):
    import numpy as np
    from sft31_attention_tail_audit_v1 import tensor, values
    from sft31_sdpa_fp64_reference_v1 import metrics
    with np.load(case['FP64_proof']) as proof:
        rows, heads = proof['rows'].tolist(), proof['heads'].tolist()
        reference = {'gQ': proof['reference64'], 'Y': proof['forward64']}
    require(rows == case['fixed_reference_rows'] and heads == case['reference_heads'], 'Original fixed reference cohort differs')
    output = {}
    for name, ref in reference.items():
        bits = tensor(Path(path), name)[0]
        if name == 'Y': bits = bits.transpose(1, 0, 2)
        raw = bits[heads][:, rows]
        report, elements, row_failures = metrics(ref, values(raw), rows, heads, policy)
        report.update(exact_zero_reference_row_failures=int(np.sum(row_failures & (np.linalg.norm(ref, axis=-1) == 0))),
            reference_rows=rows, reference_heads=heads, policy_changed=False)
        output[name] = report
    return output


def largest_rows(path, retained, name):
    import numpy as np
    from sft31_attention_tail_audit_v1 import tensor, values
    a, b = [tensor(Path(p), name)[0] for p in (path, retained)]
    if name == 'Y': a, b = a.transpose(1, 0, 2), b.transpose(1, 0, 2)
    rows = []
    for head in range(a.shape[0]):
        delta = values(a[head]) - values(b[head])
        rms = np.sqrt(np.mean(delta ** 2, axis=-1))
        for token in sorted(range(len(rms)), key=lambda t: (-rms[t], t))[:32]:
            rows.append({'head': head, 'token': token, 'row_RMSE': float(rms[token]),
                'max_abs': float(np.max(np.abs(delta[token]))),
                'unequal_elements': int(np.count_nonzero(a[head, token] != b[head, token]))})
    return sorted(rows, key=lambda r: (-r['row_RMSE'], r['head'], r['token']))[:32]


def analyze(job_path, prespec):
    import numpy as np
    from sft31_attention_tail_audit_v1 import tensor
    path, plan, runtime, receipt = admission(job_path, prespec)
    cases = []
    for declared, observed in zip(plan['cases'], runtime['cases']):
        require(observed['rank'] == declared['rank'] and observed['tokens'] == declared['tokens']
            and observed['original_operand_layouts'] == declared['actual_operand_layouts']
            and observed['prior_native_FP64_failures'] == declared['retained_strict_FP64'], 'Actual case/layout/failure lineage differs')
        for source, inventory in [(declared['arrays'], 'fixture_sha256'), (declared['metadata'], 'source_sha256'),
                (declared['FP64_proof'], 'reference_sha256'), (declared['retained_deterministic_proof'], 'reference_sha256')]:
            require(sha(source) == plan[inventory][source], 'Retained represented fixture/reference changed')
        meta = read(declared['metadata'])
        require(meta['configuration'] == declared['actual_configuration']
            and meta['configuration']['window'] is None and meta['configuration']['scaling'] == 1.
            and meta['configuration']['groups'] == 8 and meta['configuration']['layer_idx'] == 5
            and {key: meta['layouts']['attention.' + key] for key in ('Q', 'K', 'V', 'gO')} == declared['actual_operand_layouts'],
            'Actual absolute causal/global/scale/represented stride contract changed')
        retained = Path(declared['retained_deterministic_proof'])
        retained_info = proof_info(retained, declared['tokens'])
        historical = accuracy(retained, declared, plan['policy'])['gQ']
        for key in ('element_budget_pass', 'row_budget_pass', 'element_violations', 'row_violations', 'significant_error_count'):
            require(historical[key] == declared['retained_strict_FP64'][key], 'Original failure count/verdict changed')
        require([s['index'] for s in observed['stages']] == list(range(4))
            and [s['mode'] for s in observed['stages']] == SEQUENCE, 'Actual four replay sequence differs')
        stages, paths, infos = [], [], []
        for stage in observed['stages']:
            proof = Path(stage['proof']).resolve()
            require(proof.is_relative_to((path / 'worker').resolve()) and sha(proof) == stage['proof_sha256'], 'Full proof location/hash differs')
            info = proof_info(proof, declared['tokens'])
            require({name: info[name]['bytes_sha256'] for name in TENSORS} == stage['tensor_bytes_sha256'], 'Serialized BF16 tensor payload differs')
            require(stage['full_output_finite'] is True and stage['same_device_native_forward_bytes_exact'] is True,
                'Worker finite/same-device forward witness differs')
            comparisons = compare_proofs(proof, info, retained, retained_info)
            retained_equal = comparisons['Y']['bytes_exact']
            require(retained_equal == stage['retained_forward_bytes_exact'], 'Retained architecture forward diagnostic differs')
            retained_gate = plan['target']['physical_GPU'] == 3 and stage['mode'] == 'native'
            require(stage['retained_forward_is_gate'] == retained_gate and (not retained_gate or retained_equal),
                'Same-architecture original native forward gate failed')
            native_equal = True if not paths else compare_proofs(proof, info, paths[0], infos[0])['Y']['bytes_exact']
            require(native_equal and native_equal == stage['same_device_native_forward_bytes_exact'],
                'Candidate/native-repeat Y differs from fresh same-device native0')
            q0 = tensor(proof, 'gQ')[0, :, 0]
            zero = not bool(np.any(q0 & 0x7fff))
            require(zero == stage['singleton_gQ_entire_row_exact_zero'], 'Whole singleton row witness differs')
            observations = stage['native_attention_call_observations']
            if stage['mode'] == 'singleton':
                require(zero and len(observations) == 8 * ((declared['tokens'] + 1023) // 1024)
                    and sum(o['singleton'] for o in observations) == 8, 'Actual singleton geometry/call count differs')
                for o in observations:
                    require(o['query_shape'][1] == 4 and o['key_shape'][1] == 1 and o['window'] is None
                        and o['scaling'] == 1. and o['k_start'] == 0
                        and o['singleton'] == (o['q_start'] == 0 and o['query_shape'][2] >= 2),
                        'Observed direct-value predicate differs from geometry')
            else: require(observations == [], 'Native baseline executed candidate helper')
            assessed = accuracy(proof, declared, plan['policy'])
            require(assessed == stage['fixed_FP64'], 'Independent original FP64 metric assessment differs')
            rows = {name: largest_rows(proof, retained, name) for name in TENSORS}
            stages.append({'index': stage['index'], 'mode': stage['mode'], 'full_proof_finite': True,
                'versus_retained_stage2': comparisons, 'singleton_Q0_exact_zero': zero,
                'fixed_FP64': assessed, 'largest32_full_array_disagreement_rows': rows})
            paths.append(proof); infos.append(info)
        repeat = {mode: compare_proofs(paths[i], infos[i], paths[i + 1], infos[i + 1])
            for mode, i in [('native', 0), ('singleton', 2)]}
        candidate_pass = all(s['fixed_FP64'][name]['element_budget_pass'] and s['fixed_FP64'][name]['row_budget_pass']
            for s in stages[2:] for name in ('gQ', 'Y'))
        cases.append({'rank': declared['rank'], 'tokens': declared['tokens'], 'historical_native_failure_preserved': historical,
            'stages': stages, 'same_implementation_repeatability': repeat,
            'candidate_fixed_gQ_and_forward_gates_pass': candidate_pass,
            'full_gK_gV_FP64_assessed': False, 'complete_VJP_qualified': False})
    passed = all(c['candidate_fixed_gQ_and_forward_gates_pass'] for c in cases)
    return {'schema': 'sft31_causal_singleton_independent_readout_v1',
        'status': 'SINGLETON_HYPOTHESIS_SCREEN_PASS_ONLY' if passed else 'STRICT_FAILURES_RETAINED_HYPOTHESIS_SCREEN_ONLY',
        'physical_GPU': plan['target']['physical_GPU'], 'GPU_capability': plan['target']['GPU_capability'],
        'UUID': plan['target']['UUID'], 'cases': cases, 'candidate_fixed_gQ_forward_gates_pass': passed,
        'singleton_semantics_and_finite_pass': True, 'original_native_failures_preserved': True,
        'source_and_receipt_admitted': True, 'complete_VJP_qualified': False,
        'full_gK_gV_FP64_assessed': False, 'training_quality': 'UNMEASURED',
        'performance_comparison': False, 'promotion': False, 'hardware_limit_proven': False,
        'evidence': {'job': str(path), 'plan_sha256': runtime['plan_sha256'], 'GPU_receipt_wall_seconds': receipt['wall_seconds'],
            'reader_sha256': sha(__file__)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--job', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'dispatch_allowed': False, 'Torch_imported': 'torch' in sys.modules, 'arrays_read': False})); return
    require(args.plan and args.job and args.output, 'Plan/job/fresh output required')
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *unused: (_ for _ in ()).throw(RuntimeError('120-second CPU deadline')))
    signal.setitimer(signal.ITIMER_REAL, 120)
    prespec = read(args.plan)
    require(prespec['schema'] == 'sft31_causal_singleton_CPU_readout_plan_v1' and prespec['dispatch_allowed'] is True,
        'Root CPU admission is required before arrays')
    require(len(os.sched_getaffinity(0)) == 2 and not args.output.exists(), 'Inherited two cores/fresh output required')
    for source, expected in prespec['source_sha256'].items(): require(sha(source) == expected, 'Frozen readout source changed')
    result = analyze(args.job, prespec)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    elapsed = time.monotonic() - began
    require(elapsed <= 120 and rss <= 2 * 2 ** 30 and 'torch' not in sys.modules, 'CPU source/resource/framework bound failed')
    result['CPU_resources'] = {'wall_seconds': elapsed, 'peak_RSS_bytes': rss,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'Torch_imported': False, 'GPU_calls': 0}
    with args.output.open('x') as stream: json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps({'output': str(args.output), 'status': result['status'], 'CPU_resources': result['CPU_resources']}))


if __name__ == '__main__':
    main()
