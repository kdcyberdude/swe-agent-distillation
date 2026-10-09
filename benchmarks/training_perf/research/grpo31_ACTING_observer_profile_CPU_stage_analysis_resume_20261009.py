"""Held descriptive stage analysis of an independently C0-qualified fixed call."""
import math
from pathlib import Path
from types import FunctionType

import grpo31_SHARED_BASE_retained_CPU_readout_resume_20261008 as original

HERE, ROOT = original.HERE, original.ROOT
PREFIX = 'grpo31-ACTING-observer-profile-CPU-wall-stage-analysis-'
PREP = HERE / (PREFIX + 'ready-preparation-v1.json')
ACTUAL = HERE / (PREFIX + 'admitted-plan-v1.json')
OUTPUT = HERE / (PREFIX + 'result-v1.json')
require, sha, read = original.require, original.sha, original.read

if sha(original.__file__) != '3fcdfb04056cb2259a0c9cf4d04c704c9cec44a03f199c7eea48939ac490fd5a':
    raise ValueError('Original CPU admission body changed')

COPY = 'full_row_copy_sync_numpy_bytes'
HEAD = 'independent_FP32_head_math_and_scalar_sync'
HASH = 'full_row_SHA256_constructor'
FILE_HASH = 'source_file_read_and_SHA256'
RAW = 'witness_encode_write_flush_fsync:current-head-raw'
COMMIT = 'witness_encode_write_flush_fsync:current-head-worker'
WORKER = 'witness_encode_write_flush_fsync:worker'
SAMPLER = 'original_native_sampler_total'
OBSERVE = 'CURRENT_observe_native_call_total'


def analyze_timing(timing, n, elapsed):
    require(timing['mode'] == 'wall' and timing['GPU_synchronizations_added'] == 0
        and timing['native_CURRENT_function_bytecode_unchanged'] is True
        and timing['nested_stage_times_not_additive'] is True
        and timing['copy_wall_includes_prior_GPU_readiness'] is True,
        'Original descriptive wall timing contract')
    require(math.isfinite(elapsed) and elapsed > 0, 'Finite actual HTTP duration')
    expected = {COPY: 2*n, HEAD: n, HASH: 2*n, FILE_HASH: 2*n,
        RAW: n, COMMIT: n, WORKER: n, SAMPLER: n, OBSERVE: n}
    require(set(timing['stages']) == set(expected), 'Exact original timed function coverage')
    stages = {}
    for name, count in expected.items():
        row = timing['stages'][name]
        require(row['count'] == count and row['exceptions'] == 0
            and all(type(row[key]) is int and row[key] >= 0 for key in ('sum_ns', 'min_ns', 'max_ns'))
            and row['min_ns'] <= row['max_ns'] and row['sum_ns'] >= count*row['min_ns']
            and row['sum_ns'] <= count*row['max_ns'], 'Original exact finite stage counts: ' + name)
        stages[name] = dict(count=count, seconds=row['sum_ns']/1e9,
            mean_ms=row['sum_ns']/count/1e6, min_ms=row['min_ns']/1e6, max_ms=row['max_ns']/1e6,
            fraction_of_actual_HTTP_wall=row['sum_ns']/1e9/elapsed)
    sums = {name: row['sum_ns'] for name, row in timing['stages'].items()}
    # Only these five nonoverlapping calls are wholly inside observe. File SHA
    # combines its inside-observe manifest check and outside-observe raw receipt.
    remaining = sums[OBSERVE] - sum(sums[k] for k in (SAMPLER, COPY, HEAD, HASH, RAW))
    require(remaining >= 0, 'No overlapping component totals subtracted twice')
    sha_bound = sums[HASH]/2/1e9
    ranking = sorted((COPY, HEAD, HASH, FILE_HASH, RAW, COMMIT, WORKER),
        key=lambda key: sums[key], reverse=True)
    return dict(actual_HTTP_seconds=elapsed, tokens=n, stages=stages,
        component_ranking=ranking,
        observe_unattributed_seconds_interval=[max(0, remaining-sums[FILE_HASH])/1e9, remaining/1e9],
        one_identical_full_row_SHA_reuse_max_saving_seconds=sha_bound,
        one_identical_full_row_SHA_reuse_max_HTTP_fraction=sha_bound/elapsed,
        FP32_head_scalar_sync_candidate_total_stage_upper_bound_seconds=sums[HEAD]/1e9,
        FP32_head_scalar_sync_candidate_saving_unknown=True,
        ranges_decision='Use first8 CUDA ranges to separate queued readiness, head kernels and scalar transfer before attributing copy/head wall to bandwidth or arithmetic.',
        candidate_preconditions={
            'SHA_reuse': 'Keep both full-row copies and exact before==after guard, reuse one SHA only after equality; all stored witnesses unchanged.',
            'single_head_scalar': 'Keep represented FP32 row[token]-logsumexp exactly; transfer scalar once and preserve finite/nonpositive predicate and selected CURRENT checks.',
            'write_or_copy_removal': 'No authority: retained pre/post rows, source checks and per-witness durable writes remain required.'},
        nested_totals_summed=False, wall_proxy_is_hardware_bandwidth=False,
        null_CPU_timer_calibration_used_as_GPU_overhead=False,
        statistical_performance_or_hardware_limit_qualification=False)


def closed_cpu(evidence):
    job, launch, receipt, result, plan = (read(evidence[k]['path'])
        for k in ('job', 'launch', 'receipt', 'result', 'plan'))
    require(receipt['exit_code'] == 0 and receipt['timed_out'] is False
        and receipt.get('resource_violation') is None, 'Strict original CPU C0 required')
    require(job['kind'] == 'cpu' and job['gpus'] == launch['gpus'] == []
        and job['cpu_threads'] == job['worker_threads'] == 1 and job['max_ram_gib'] == 2
        and job['timeout_seconds'] == 120 and launch['job_sha256'] == sha(evidence['job']['path'])
        and job['source_sha256'] == launch['source_sha256']
        and job['source_sha256'][evidence['plan']['path']] == sha(evidence['plan']['path'])
        and result['CPU_plan'] == {'path': evidence['plan']['path'], 'sha256': sha(evidence['plan']['path'])},
        'Actual original strict CPU result/queue/source closure')
    require(result['status'] == 'STRICT_ACTING_FIXED_CALL_WITNESSES_CHECKED'
        and result['actual_GPU_exit_code'] == 0 and result['actual_exact_cleanup_verified'] is True
        and result['exact_output_tokens_diagnostic'] is True
        and result['whole_cycle_or_hardware_limit_or_quality_qualified'] is False
        and result['optimizer_admission'] is False and result['K6_admission'] is False,
        'Earned selected CURRENT/native/terminal/cleanup only')
    return result, plan


def assess(plan):
    wall, wall_plan = closed_cpu(plan['wall_CPU'])
    control, control_plan = closed_cpu(plan['control_CPU'])
    require(wall['mode'] == 'wall' and control['mode'] == 'original_control'
        and wall['ACTING']['generated_token_ids'] == control['ACTING']['generated_token_ids']
        and wall['ACTING']['tokens'] == control['ACTING']['tokens'] == 224,
        'Same original represented fixed ACTING outputs')
    durations = {}
    for mode, result, source in [('wall', wall, wall_plan), ('original_control', control, control_plan)]:
        path = Path(source['artifact'])/'request/transport.json'
        require(result['late_sealed_source_sha256'].get(str(path)) == sha(path),
            'Original strict CPU sealed actual transport')
        transport = read(path)
        durations[mode] = transport['elapsed_seconds']
    analysis = analyze_timing(wall['timing'], wall['ACTING']['tokens'], durations['wall'])
    return dict(schema='ACTING_original_fixed_call_descriptive_stage_analysis_v1',
        status='DESCRIPTIVE_ACTING_STAGES_ANALYZED_AFTER_STRICT_CPU_C0', analysis=analysis,
        strict_wall_CPU_evidence=plan['wall_CPU'], strict_control_CPU_evidence=plan['control_CPU'],
        actual_HTTP_durations=durations,
        control_wall_ratio_descriptive_only=durations['original_control']/durations['wall'],
        numerical_guards_reused_without_recalculation=True, original_pending_epochs=[2,3,4,5],
        GPU_HTTP_framework_service_calls=0, original_episode_replayed=False,
        optimizer_admission=False, K6_admission=False, full_policy_quality_or_hardware_limit_authority=False,
        performance_qualified=False)


def main():
    namespace = dict(original.__dict__, __file__=str(Path(__file__).resolve()),
        PREP=PREP, ACTUAL=ACTUAL, assess=assess)
    for name in ('admission', 'main'):
        function = original.__dict__[name]
        namespace[name] = FunctionType(function.__code__, namespace, function.__name__,
            function.__defaults__, function.__closure__)
    namespace['main']()


if __name__ == '__main__':
    main()
