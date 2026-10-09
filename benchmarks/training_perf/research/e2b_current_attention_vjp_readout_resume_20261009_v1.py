"""Default-off independent CPU readout of joined current full-attention VJP."""
import argparse
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from e2b_global_triangular_qk_operation_resume_20261008_v2 import require, sha, read, write
from e2b_current_attention_vjp_resume_20261009_v1 import protected, full_metric


def assess(job, plan_path, output):
    started = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Independent current VJP120s')))
    signal.setitimer(signal.ITIMER_REAL, 120)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and len(os.sched_getaffinity(0)) == 1 and not output.exists(), 'Empty CUDA, one CPU and fresh output required')
    output.mkdir()
    plan = read(plan_path)
    protected(read(plan['preparation']), plan)
    manifest, launch, receipt = [read(job / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    require(manifest['label'] == job.name == receipt['label'] and manifest['kind'] == 'diagnostic'
            and manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [1] and launch['uuids'] == [plan['UUID']]
            and manifest['cpu_threads'] == manifest['worker_threads'] == 1 and manifest['max_ram_gib'] == 16
            and manifest['timeout_seconds'] == 300 and manifest['max_gpu_memory_mib'] == {'1': 12288}, 'Actual operation envelope differs')
    require(sha(job / 'job.json') == launch['job_sha256'] and manifest['source_sha256'] == launch['source_sha256']
            == {**plan['source_sha256'], str(plan_path): sha(plan_path)}, 'Exact admitted archived operation closure required')
    for digest in set(manifest['source_sha256'].values()):
        require(sha(job / 'sources' / digest) == digest, 'Archived operation source changed')
    require(receipt['reason'] == 'completed' and not receipt['timed_out'] and not receipt.get('resource_violation')
            and 0 < receipt['wall_seconds'] <= 300, 'Operation completion/resources failed')
    runtime = read(job / 'worker/current-full-VJP-result.json')
    require(runtime['worker_sha256'] == plan['worker_sha256'] and runtime['plan_sha256'] == sha(plan_path)
            and read(job / 'worker/executed-plan.json') == plan and runtime['physical_GPU'] == 1
            and runtime['CPU_affinity'] == launch['cores'] and runtime['UUID'] == plan['UUID']
            and runtime['numerical_policy'] == plan['numerical_policy'] and runtime['worker_seconds'] <= 270
            and runtime['peak_RSS_bytes'] <= 16 * 2**30 and runtime['peak_reserved_bytes'] <= 11 * 2**30
            and runtime['precision_flags_restored'] and runtime['native_extension_restored']
            and runtime['current_full_attention_VJP_qualified'] is False and runtime['training_quality_qualified'] is False,
            'Actual runtime source/numerical contract/restoration differs')
    result = dict(status='CURRENT_INPUT_IDENTITY_JOIN_FAILED_MINIMAL_CAPTURE_REQUIRED', qualified=False,
                  numerical_qualification=False, training_quality_qualification=False, broader_quality_qualification=False,
                  controlled_training_performance=False, automatic_promotion=False, GPU_receipt=receipt,
                  operation_result=dict(path=str(job / 'worker/current-full-VJP-result.json'), sha256=sha(job / 'worker/current-full-VJP-result.json')),
                  identity_join_pass=runtime['identity_join_pass'], error=runtime['error'], cases=[], policy=plan['numerical_policy'])
    if runtime['identity_join_pass'] and runtime['completed']:
        require(receipt['exit_code'] == 0 and runtime['error'] is None and all(runtime['identity_joins'].values())
                and runtime['new_F64_QK_GEMMs'] == 0 and all(v['gK_sum_bytes_exact'] and v['gV_sum_bytes_exact'] for v in runtime['shared_reduction'].values()), 'Earned represented input/reduction joins required')
        import numpy as np
        arrays = {}
        for link in runtime['retained_arrays']:
            require(Path(link['path']).is_relative_to(job / 'worker') and Path(link['path']).stat().st_size == link['bytes']
                    and sha(link['path']) == link['sha256'], 'Retained output/reference changed')
            arrays[link['role']] = np.load(link['path'], mmap_mode='r', allow_pickle=False)
        for case in runtime['cases']:
            head = case['head']
            row = dict(head=head, metrics={})
            for name, original in case['metrics'].items():
                reference = arrays['head' + str(head) + '-' + name + '-reference64']
                metrics = {arm: full_metric(reference, arrays[arm + '-' + name + '-BF16'][head]) for arm in ('native', 'candidate')}
                require(all(metrics[arm] == original[arm] for arm in metrics), 'Independent full-reference arithmetic assessment differs')
                row['metrics'][name] = metrics
            result['cases'].append(row)
        shared = {}
        for name, original in runtime.get('shared_F64_metrics', {}).items():
            reference = arrays['shared-' + name + '-reference64']
            metrics = {arm: full_metric(reference, arrays[arm + '-' + name + '-BF16']) for arm in ('native', 'candidate')}
            require(all(metrics[arm] == original[arm] for arm in metrics), 'Independent shared-reduction reference assessment differs')
            shared[name] = metrics
        passed = len(result['cases']) == 8 and set(shared) == {'gK', 'gV'} and all(
            m['candidate']['coordinate_and_each_row_gates_pass'] for c in result['cases'] for m in c['metrics'].values()) and all(
            m['candidate']['coordinate_and_each_row_gates_pass'] for m in shared.values())
        require(passed == runtime['candidate_full_F64_gates_pass'], 'Independent coverage/decision differs')
        result.update(status='CURRENT_JOINED_ALL8_FULL_F64_VJP_PASS' if passed else 'CURRENT_JOINED_FULL_F64_VJP_STRICT_FAILURE_RETAINED',
                      qualified=passed, numerical_qualification=passed, shared_F64_metrics=shared,
                      native_reference_failures_are_diagnostic=True, same_represented_Q_K_V_and_incoming_AV_all_arms=True,
                      original_per_head_BF16_then_shared_reduction_identity=runtime['shared_reduction'],
                      minimum_equivalent_quality_time_unknown=True, current_whole_training_recipe_qualified=False)
    else:
        require(receipt['exit_code'] != 0 and runtime['error'] is not None, 'Identity failure must retain actual operation failure')
    require(not any(name in sys.modules for name in ('torch', 'triton', 'safetensors')), 'CPU readout imported GPU framework')
    result['CPU'] = dict(seconds=time.monotonic() - started, affinity=sorted(os.sched_getaffinity(0)),
                         peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, GPU_framework_calls=0)
    signal.setitimer(signal.ITIMER_REAL, 0)
    write(output / 'current-full-VJP-independent-result.json', result)
    print(result['status'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--job', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"dispatch_allowed":false,"GPU_framework_calls":0}')
    else:
        require(args.job and args.plan and args.output, 'Actual closed operation plan/job and fresh output required')
        assess(args.job, args.plan, args.output)
