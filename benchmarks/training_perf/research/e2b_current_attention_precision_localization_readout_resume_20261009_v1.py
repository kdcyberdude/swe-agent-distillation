"""Default-off independent CPU assessment of retained head0 precision ablations."""
import argparse
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from e2b_current_attention_precision_localization_resume_20261009_v1 import protected, require, sha, read, write, full_metric


def assess(job, plan_path, output):
    started = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Head0 independent readout150s')))
    signal.setitimer(signal.ITIMER_REAL, 150)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and len(os.sched_getaffinity(0)) == 1 and not output.exists(),
            'Empty CUDA, one CPU and fresh output required')
    plan = read(plan_path)
    protected(read(plan['preparation']), plan)
    manifest, launch, receipt = [read(job / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    require(manifest['label'] == job.name == receipt['label'] and manifest['kind'] == 'diagnostic'
            and manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [1] and launch['uuids'] == [plan['UUID']]
            and manifest['cpu_threads'] == manifest['worker_threads'] == 1 and manifest['max_ram_gib'] == 12
            and manifest['timeout_seconds'] == 300 and manifest['max_gpu_memory_mib'] == {'1': 8192}, 'Actual envelope differs')
    require(manifest['source_sha256'] == launch['source_sha256'] == {**plan['source_sha256'], str(plan_path): sha(plan_path)}
            and sha(job / 'job.json') == launch['job_sha256'], 'Admitted source/archive identity differs')
    for digest in set(manifest['source_sha256'].values()):
        require(sha(job / 'sources' / digest) == digest, 'Archived source changed')
    require(receipt['reason'] == 'completed' and not receipt['timed_out'] and not receipt.get('resource_violation')
            and 0 < receipt['wall_seconds'] <= 300, 'Worker completion/resource receipt failed')
    runtime = read(job / 'worker/head0-precision-localization-result.json')
    require(read(job / 'worker/executed-plan.json') == plan and runtime['worker_sha256'] == plan['worker_sha256']
            and runtime['plan_sha256'] == sha(plan_path) and runtime['UUID'] == plan['UUID'] and runtime['physical_GPU'] == 1
            and runtime['CPU_affinity'] == launch['cores'] and runtime['numerical_policy'] == plan['numerical_policy']
            and runtime['worker_seconds'] <= 270 and runtime['peak_RSS_bytes'] <= 12 * 2**30
            and runtime['peak_reserved_bytes'] <= 7 * 2**30 and runtime['precision_flags_restored']
            and runtime['new_FP64_GEMMs'] == 0 and runtime['candidate_numerical_qualification'] is False
            and runtime['training_quality_qualification'] is False and runtime['automatic_promotion'] is False,
            'Actual source/resource/restoration/scope differs')
    result = dict(status='HEAD0_LOCALIZATION_IDENTITY_OR_RUNTIME_FAILURE_RETAINED', diagnostic_complete=False,
                  candidate_numerical_qualification=False, training_quality_qualification=False, broader_quality_qualification=False,
                  controlled_performance=False, automatic_promotion=False, GPU_receipt=receipt, error=runtime['error'],
                  operation_result=dict(path=str(job / 'worker/head0-precision-localization-result.json'),
                                        sha256=sha(job / 'worker/head0-precision-localization-result.json')),
                  policy=plan['numerical_policy'], stages=[], same_represented_inputs=runtime.get('identity_join_pass', False))
    if runtime['completed']:
        require(receipt['exit_code'] == 0 and runtime['error'] is None and runtime['identity_join_pass']
                and all(runtime['identity_joins'].values()) and runtime['new_FP32_GEMMs'] == 15
                and runtime['new_BF16_GEMMs'] == 1, 'Completed replay/GEMM coverage differs')
        import numpy as np
        arrays = {}
        for link in runtime['retained_arrays']:
            require(Path(link['path']).is_relative_to(job / 'worker') and Path(link['path']).stat().st_size == link['bytes']
                    and sha(link['path']) == link['sha256'], 'Retained diagnostic output changed')
            arrays[link['role']] = np.load(link['path'], mmap_mode='r', allow_pickle=False)
        references = {}
        for name, link in plan['full_references'].items():
            require(Path(link['path']).stat().st_size == link['bytes'] and sha(link['path']) == link['sha256'], 'Original FP64 reference changed')
            references[name] = np.load(link['path'], mmap_mode='r', allow_pickle=False)
        expected = {'QK64_to_FP32_all_FP32': set(references), 'native_QK16_P32_dP32_dS32': set(references),
                    'native_QK16_P16_forward': {'Y', 'per_head_gV'},
                    'native_QK16_P32_dP16_dS32': {'gQ', 'per_head_gK'},
                    'native_QK16_P32_dP16_dS16': {'gQ', 'per_head_gK'}}
        require([x['stage'] for x in runtime['stages']] == list(expected), 'Fixed ablation ladder incomplete')
        for stage in runtime['stages']:
            name = stage['stage']
            require(set(stage['metrics']) == expected[name], 'Ablation output scope differs')
            row = dict(stage=name, metrics={})
            for tensor in expected[name]:
                fp32, bits = [arrays[name + '-' + tensor + '-' + suffix] for suffix in ('FP32', 'BF16')]
                require(fp32.dtype == np.float32 and bits.dtype == np.uint16 and fp32.shape == bits.shape == references[tensor].shape
                        and np.isfinite(fp32).all(), 'Finite complete same-reference output required')
                metric = full_metric(references[tensor], bits)
                delta = fp32.astype(np.float64) - references[tensor]
                metric['unrounded_FP32_relative_L2'] = float(np.linalg.norm(delta) / np.linalg.norm(references[tensor]))
                metric['unrounded_FP32_max_absolute_error'] = float(np.max(np.abs(delta)))
                require(metric == stage['metrics'][tensor], 'Independent strict/error distribution assessment differs')
                row['metrics'][tensor] = metric
            row['strict_gates_diagnostic_only'] = all(x['coordinate_and_each_row_gates_pass'] for x in row['metrics'].values())
            require(row['strict_gates_diagnostic_only'] == stage['strict_gates_diagnostic_only'], 'Diagnostic gate decision differs')
            result['stages'].append(row)
        require(sum(len(x['metrics']) for x in result['stages']) == 14, 'Fixed 14-output numerical coverage differs')
        result.update(status='HEAD0_ROUNDING_SITE_DIAGNOSTIC_INDEPENDENTLY_REPRODUCED', diagnostic_complete=True,
                      new_FP64_GEMMs=0, gate_failures_do_not_waive_original_policy=True,
                      interpretation='Nonadditive one-head error localization only. Native Jacobian/order and shared-head rounding remain separate; no candidate, speed or hardware-limit qualification.')
    else:
        require(receipt['exit_code'] != 0 and runtime['error'] is not None, 'Failed diagnostic must retain actual error')
    require(not any(name in sys.modules for name in ('torch', 'triton', 'safetensors')), 'Independent CPU reader imported GPU framework')
    result['CPU'] = dict(seconds=time.monotonic() - started, affinity=sorted(os.sched_getaffinity(0)),
                         peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, GPU_framework_calls=0)
    output.mkdir()
    write(output / 'head0-precision-localization-independent-result.json', result)
    signal.setitimer(signal.ITIMER_REAL, 0)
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
        require(args.job and args.plan and args.output, 'Actual completed GPU job and admission plan required')
        assess(args.job, args.plan, args.output)
