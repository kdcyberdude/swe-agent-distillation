"""Closed epoch2 first-local-timeout readout; small metadata only."""
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'grpo31-TRAIN7-independent-epoch2-resume-20261008'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_TRAIN7_fastapi13786_epoch2_resume_20261008_v3'
EPISODE = ROOT / 'grpo_workstation_lab/experiments/GRPO31TRAIN7FASTAPI13786E2OCT08BATTEMPT2'
ATTEMPT = EPISODE / 'group/attempt_02_seed_2026092902'
READ_BYTES = 0


def require(value, message):
    if not value:
        raise ValueError(message)


def small(path):
    global READ_BYTES
    require(Path(path).stat().st_size <= 2**20, 'Small closed source/control metadata only')
    data = Path(path).read_bytes(); READ_BYTES += len(data)
    require(READ_BYTES <= 8 * 2**20, 'Eight MiB read budget')
    return data


def read(path):
    return json.loads(small(path))


def link(path):
    return {'path': str(Path(path).resolve()), 'sha256': hashlib.sha256(small(path)).hexdigest()}


def main():
    began = time.monotonic()
    require(sorted(os.sched_getaffinity(0)) == [45], 'CPU45/math1 source-only readout')
    paths = {'GPU_receipt': JOB/'receipt.json', 'closed_phase': JOB/'worker/result.json',
        'bounded_episode': EPISODE/'bounded-episode-result.json', 'episode_terminal': EPISODE/'actual-terminal-owned.json',
        'controls': EPISODE/'actual-pre-episode-controls.json', 'lifetime': EPISODE/'attempt-lifetime-admission.json',
        'inner_collection': ATTEMPT/'collection_attempt_result_v1.json', 'inner_Docker_cleanup': ATTEMPT/'parent_owned_Docker_cleanup_v1.json',
        'runner_incomplete': ATTEMPT/'result.json', 'ACTING_telemetry': ATTEMPT/'llm_requests.jsonl',
        'context_events': ATTEMPT/'context_events.jsonl'}
    refs = {name: link(path) for name, path in paths.items()}
    receipt, phase, bounded, terminal, controls, lifetime, collection, cleanup, runner = (
        read(paths[name]) for name in ['GPU_receipt', 'closed_phase', 'bounded_episode', 'episode_terminal',
            'controls', 'lifetime', 'inner_collection', 'inner_Docker_cleanup', 'runner_incomplete'])
    require(receipt['exit_code'] == 1 and not receipt['timed_out'] and phase['completed'] is False
        and phase['error'] == {'type': 'ValueError', 'message': 'Original episode did not complete; retain failure'}
        and phase['attempt_results'] == [] and collection == bounded['result']
        and collection['status'] == 'timeout' and collection['error_type'] == 'TimeoutError'
        and collection['error'] == 'attempt deadline; owned process group terminated'
        and controls['episode_timeout_seconds'] == 1800 and controls['retry_count'] == 0
        and collection['rollout_index'] == 2 and collection['seed'] == 2026092902
        and 'reward' not in collection and 'resolved' not in collection and runner['status'] == 'running',
        'Original local1800s timeout before outer generic phase error; no original terminal reward')
    records = [json.loads(line) for line in small(paths['ACTING_telemetry']).splitlines()]
    starts = [row for row in records if row['event'] == 'model_call_started']
    completed = [row for row in records if row['event'] == 'model_call_completed']
    require(len({row['call_id'] for row in starts}) == len(starts)
        and len({row['call_id'] for row in completed}) == len(completed)
        and all(row['status'] == 200 and row.get('error') is None for row in completed),
        'Unique actually returned ACTING HTTP calls')
    require(all(row['requested_parameters']['seed'] == 2026092902
        and row['requested_parameters']['max_tokens'] == 2048
        and row['requested_parameters']['temperature'] == row['requested_parameters']['top_p'] == 1
        and row['forwarded_parameters'] == row['requested_parameters'] for row in starts),
        'Original actor sampling and token caps unchanged')
    require(all(datetime.fromisoformat(left['finished_at']) <= datetime.fromisoformat(right['started_at'])
        for left, right in zip(completed, completed[1:])), 'Completed actor durations do not overlap')
    done = {row['call_id'] for row in completed}
    pending = [{'call_id': row['call_id'], 'started_at': row['started_at']} for row in starts if row['call_id'] not in done]
    contexts = [json.loads(line) for line in small(paths['context_events']).splitlines()]
    chunks = [row for row in contexts if row['event'] == 'summary_chunk_accepted']
    compactions = [row for row in contexts if row['event'] == 'compaction']
    actor_seconds = sum(row['elapsed_seconds'] for row in completed)
    summary_seconds = sum(row['seconds'] for row in compactions)
    chunk_seconds = sum(row['seconds'] for row in chunks)
    elapsed = [row['elapsed_seconds'] for row in completed]
    capped = [row for row in completed if row['usage']['completion_tokens'] == 2048]
    require(len(starts) == 53 and len(completed) == 52 and len(pending) == 1
        and len(compactions) == 2 and len(chunks) == 4 and all(row['attempts'] == 1 for row in chunks)
        and runner['max_steps'] == 60 and runner['summary_max_tokens'] == 2048
        and runner['compaction_threshold'] == 24576, 'Exact retained control/telemetry counts')
    sources = {str(path): link(path)['sha256'] for path in [Path(__file__).resolve(),
        ROOT/'grpo_workstation_lab/adapters/group_rollout_real5_v1.py',
        ROOT/'grpo_workstation_lab/adapters/fresh_grounded_K6_group_entry_v1.py',
        ROOT/'benchmarks/resum_context.py', ROOT/'benchmarks/telemetry_proxy.py']}
    source_timeout = small(ROOT/'grpo_workstation_lab/adapters/group_rollout_real5_v1.py').decode()
    require('raise TimeoutError("attempt deadline; owned process group terminated") from exc' in source_timeout,
        'Local timeout source is preserved')
    closures = phase['closures']
    require(terminal['main_pid'] == 0 and closures['episode']['terminal_observed'] is True
        and all(closures[role]['terminal']['main_pid'] == 0 and closures[role]['private_TMP']['removed'] is True
            for role in ('acting', 'summary')) and cleanup['reconciled'] is True and closures['Docker']['reconciled'] is True,
        'Actual episode/services and owned Docker are terminal/reconciled')
    value = dict(schema='grpo31_TRAIN7_epoch2_C1_first_local_failure_metadata_audit_v1', default_off=True,
        dispatch_admitted=False, evidence=refs, source_sha256=sources,
        original_GPU={'exit_code': 1, 'queue_wall_seconds': receipt['wall_seconds'], 'phase_wall_seconds': phase['wall_seconds'],
            'queue_timed_out': False, 'outer_error': phase['error'], 'attempt_results': [], 'genuine_earned_handoff': False},
        first_local_failure={'stage': 'Original run_bounded subprocess1800s wait', 'status': 'timeout',
            'error': collection['error'], 'seed': 2026092902, 'attempt_index': 2,
            'original_episode_seconds': 1800, 'actual_wall_seconds_including_cleanup': collection['actual_wall_seconds'],
            'source': {'path': str(ROOT/'grpo_workstation_lab/adapters/group_rollout_real5_v1.py'), 'line': 36},
            'outer_episode_generic_error_is_secondary': True, 'queue_or_service_lifetime_expiry': False},
        exact_control_counts={'configured_max_steps': 60, 'verified_completed_agent_steps': None,
            'step_count_limit': 'No completed-step counter in the permitted small terminal/control metadata.52 returned model calls are not promoted to a verified step count.',
            'ACTING_calls_started': len(starts), 'ACTING_calls_completed_HTTP200': len(completed),
            'ACTING_calls_unmatched_at_terminal': pending, 'ACTING_calls_at_original2048token_cap': len(capped),
            'ACTING_finish_reasons': dict(Counter(row['response']['finish_reason'] for row in completed)),
            'SUMMARY_compactions_completed': len(compactions), 'SUMMARY_chunks_accepted': len(chunks),
            'SUMMARY_chunk_retries': sum(row['attempts']-1 for row in chunks), 'original_retry_count': 0},
        descriptive_role_time={'ACTING_GPU': [5], 'SUMMARY_GPUs': [2,3,4],
            'ACTING_completed_HTTP_seconds_sum': actor_seconds, 'ACTING_elapsed_min_seconds': min(elapsed),
            'ACTING_elapsed_median_seconds': statistics.median(elapsed), 'ACTING_elapsed_max_seconds': max(elapsed),
            'ACTING_capped2048_HTTP_seconds_sum': sum(row['elapsed_seconds'] for row in capped),
            'ACTING_prompt_tokens_completed_sum': sum(row['usage']['prompt_tokens'] for row in completed),
            'ACTING_output_tokens_completed_sum': sum(row['usage']['completion_tokens'] for row in completed),
            'ACTING_reasoning_tokens_completed_sum': sum((row['usage'].get('completion_tokens_details') or {}).get('reasoning_tokens',0) for row in completed),
            'SUMMARY_compaction_seconds_sum': summary_seconds, 'SUMMARY_chunk_seconds_sum': chunk_seconds,
            'SUMMARY_input_tokens_sum': sum(row['input_tokens'] for row in chunks),
            'SUMMARY_output_tokens_sum': sum(row['output_tokens'] for row in chunks),
            'ACTING_completed_seconds_over_original1800s': actor_seconds/1800,
            'SUMMARY_compaction_seconds_over_original1800s': summary_seconds/1800,
            'nominal1800_minus_completed_ACTING_and_SUMMARY_seconds': 1800-actor_seconds-summary_seconds,
            'accounting_limit': 'HTTP durations are rounded and exclude the unreturned final actor call. Residual includes tool/context/runner overhead and final in-flight time; it is not measured GPU idle time.',
            'hardware_or_candidate_performance_claim': False},
        cleanup_counts={'episode_main_pid': terminal['main_pid'], 'services_terminal': 2, 'private_TMP_removed': 2,
            'inner_Docker_owned_before': len(cleanup['owned_before']), 'inner_Docker_stopped': len(cleanup['stopped']),
            'inner_Docker_removed': len(cleanup['removed']), 'inner_Docker_vanished_during_rm': len(cleanup['vanished_during_rm']),
            'inner_Docker_owned_after': len(cleanup['owned_after']), 'inner_reconciled': cleanup['reconciled'],
            'outer_Docker_owned_before': len(closures['Docker']['owned_before']), 'outer_Docker_owned_after': len(closures['Docker']['owned_after']),
            'outer_reconciled': closures['Docker']['reconciled'], 'episode_inspection_errors': closures['episode']['inspection_error_count'],
            'Docker_log_race_not_first_local_failure': True},
        earned_prefix={'completed_attempt_indices': [0,1], 'pending_attempt_indices': [2,3,4,5],
            'failed_attempt2_retained_and_failure_counted': collection['failure_counted'], 'reward_or_resolved_invented': False,
            'C0_only_original_CURRENT_guide_applicable_to_this_C1': False, 'typed_prefix_advanced': False},
        next_cheap_optimization_decision=[
            'Prioritize ACTING PP1 long decode/launch overhead profiling from retained representative fixed inputs: completed actor HTTP already occupies1711.361s of the1800s window, including15 cap-length calls. Preserve exact token/sampling/q/objective/60-step/1800s semantics.',
            'Use a bounded operation or short serving screen after the exclusive profile, pinning source and numerical contract. Test launch/caching tuning first; require original native/behavior diagnostics and appropriate numerical checks before arithmetic changes. No long failed-episode replay is needed for this first decision.',
            'SUMMARY-only tuning can remove at most the observed47.1256s compaction contribution in this failed run under ideal zero-time summaries. Shared BASE residency/startup savings remain useful, but service setup happens before the separate1800s attempt clock and cannot be assumed to fix this timeout.',
            'Request a separately admitted metadata/action-count extraction only if an exact completed-step count is needed; large trajectory/token/sampler arrays were deliberately not read in this audit.',
            'Any next prescribed episode remains a separate root admission with original remaining seeds and preserved failure receipts. Do not extend time/steps, alter thinking/sampling/summary, fabricate a grade, or promote this C1 to a completed CURRENT export.'],
        admissions={'optimizer': False, 'K6': False, 'CURRENT_export': False, 'full_cycle': False, 'quality': False, 'performance': False},
        CPU={'affinity': [45], 'math_threads': 1, 'AS_limit_bytes': resource.getrlimit(resource.RLIMIT_AS)[0],
            'wall_seconds': time.monotonic()-began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'read_bytes': READ_BYTES, 'max_read_bytes': 8*2**20},
        array_or_dense_model_reads_or_hashes=False, GPU_HTTP_framework_container_service_calls=0)
    output = HERE/(PREFIX+'-C1-first-local-failure-metadata-audit-v1.json')
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n').encode()
    with output.open('xb') as stream:
        stream.write(data)
    print(json.dumps({'audit': {'path': str(output), 'sha256': hashlib.sha256(data).hexdigest()},
        'CPU': value['CPU'], 'ACTING_seconds': actor_seconds, 'SUMMARY_seconds': summary_seconds}))


if __name__ == '__main__':
    main()
