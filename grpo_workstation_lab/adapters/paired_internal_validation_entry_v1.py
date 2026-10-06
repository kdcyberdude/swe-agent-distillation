"""Four fixed parallel waves; original full episode checks, no TRAIN preparation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from types import FunctionType

import fresh_grounded_K6_group_entry_PP1_task5_24_v1 as source
import native_current_policy_geometry_dispatch_v1 as c
import paired_internal_validation_common_v1 as v
import launch_postupdate27_parallel_parent_v1 as parent
from native_current_head_verify_v1 import receipt_index


def validate_episode(row, run, manifest):
    result = source.validate_episode(row, run, manifest)
    # The original index assumes a finalized actor epoch. Later evaluation
    # waves append exact receipts; refresh this diagnostic snapshot only.
    receipt_index.cache_clear()
    c.require(result['grader_version'] == v.load(v.PLAN)['grader_version'], 'Frozen dependency-era-v5 grader required')
    stream = run / 'actual_http_calls.jsonl'
    agents = [item for item in c.rows(stream) if item['request_kind'] == 'agent']
    output = run / 'validation_current_proofs'
    output.mkdir(mode=0o700)
    strict = []
    for index, (case, http) in enumerate(zip(result['all_agent_cases'], agents)):
        c.require(case['episode_segment_index'] == index and http['request_body_sha256'] == case['native_join']['raw_request_sha256']
            and http['response_body_sha256'] == case['native_join']['raw_response_sha256'], 'Every original validation call must join exactly')
        path = output / ('http-%04d.json' % index)
        parent.p.create(path, {**http, 'endpoint': http['proxy_upstream_endpoint'] + '/chat/completions',
            'original_HTTP_stream': {'path': str(stream), 'sha256': c.sha(stream)}})
        verified = c.verify_call(manifest['binding'], case, {'path': str(path), 'sha256': c.sha(path)})
        c.require(verified['verified_policy'] == manifest['binding']['policy']
            and verified['current_policy_identity_verified'] is True
            and verified['strict_current_native_vs_behavior']['strict_selected_actions_pass'] is True
            and verified['strict_current_native_vs_behavior']['thresholds_unchanged'] == {'mean_abs': .02, 'max_abs': .1},
            'All validation actions require both unchanged strict native mean/max gates')
        strict.append(verified['strict_current_native_vs_behavior'])
    c.require(len(strict) == result['all_agent_calls'], 'Full original validation action coverage required')
    parent.p.create(output / 'all_calls_strict_result.json', {'status': 'pass', 'all_original_calls': len(strict),
        'all_original_actions': result['all_agent_actions'], 'per_call_strict_results': strict, 'optimizer_admission': False})
    return {**result, 'arm': row['arm'], 'task_number': row['task_number'], 'instance_id': row['instance_id'],
        'all_calls_strict_current_verified': True, 'validation_only': True}


# Preserve timeout, full original terminal validation, errors and Docker cleanup.
run_attempt = FunctionType(source.run_attempt.__code__, {**source.__dict__, 'validate_episode': validate_episode},
    source.run_attempt.__name__, source.run_attempt.__defaults__, source.run_attempt.__closure__)


def run_waves(manifest, deadline, attempt=run_attempt):
    results = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for wave in v.WAVES:
            def run(index):
                row = manifest['episodes'][index]
                local = {**manifest, 'binding': manifest['policy_bindings'][row['arm']],
                    'legacy_development_exposure_preserved': row['legacy_development_exposure_preserved']}
                result = attempt(row, local, deadline)
                return {**result, 'arm': row['arm'], 'task_number': row['task_number'], 'instance_id': row['instance_id']}
            results.extend(pool.map(run, wave))
    return sorted(results, key=lambda row: row['rollout_index'])


def paired_summary(results):
    complete = all(row['status'] == 'complete' for row in results)
    pairs = []
    if complete:
        ids = [identity for row in results for identity in row['request_ids']]
        c.require(len(ids) == len(set(ids)) and len({row['rollout_id'] for row in results}) == 8, 'Original validation IDs reused')
        for number, instance in v.TASKS:
            task_rows = [row for row in results if row['instance_id'] == instance]
            c.require(len({tuple(row['snapshot_identity']) for row in task_rows}) == 1
                and len({(row['grader_version'], row['grader_image_id']) for row in task_rows}) == 1,
                'Both arms/seeds require the same original task snapshot and grader')
            for seed in v.SEEDS:
                by_arm = {row['arm']: row for row in task_rows if row['seed'] == seed}
                pairs.append({'task_number': number, 'instance_id': instance, 'seed': seed,
                    'BASE_resolved': by_arm[v.ARMS[0]]['resolved'], 'final_resolved': by_arm[v.ARMS[1]]['resolved'],
                    'final_minus_BASE': by_arm[v.ARMS[1]]['reward'] - by_arm[v.ARMS[0]]['reward']})
    return {'status': 'complete_capture' if complete else 'incomplete_capture', 'paired_results': pairs,
        'incident_cluster_count': 2, 'internal_holdout_only': True, 'external_generalization_claim': False,
        'quality_improvement_verified': False, 'wholecycle_50percent_elapsed_claim': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    path = parser.parse_args().manifest.resolve()
    manifest = v.manifest_gate(c.load(path))
    FunctionType(source.owner_gate.__code__, {**source.owner_gate.__globals__, 'UNIT': manifest['unit']})(path.parent)
    parent.parent.verify_pins(manifest['source_sha256'])
    v.paired_bindings(manifest['policy_bindings'])
    bounds = c.load(path.parent / 'parent_episode_effective_bounds_v1.json')
    c.require(bounds['process_MemoryMax_bytes'] == 4294967296 and bounds['Docker_memory_limit_bytes'] == 8589934592
        and bounds['Docker_slots'] == 2, 'Original bounded controller/two Docker slots required')
    (path.parent / 'group').mkdir(mode=0o700)
    started = time.monotonic()
    results = run_waves(manifest, started + 9900 - 120)
    result = {'kind': 'paired_internal_validation_v1', **paired_summary(results),
        'episodes': [{key: value for key, value in row.items() if key != 'all_agent_cases'} for row in results],
        'planned_attempts': 8, 'terminal_attempts': len(results), 'retry_count': 0,
        'failure_attempts_including_unresolved': sum(row['failure_counted'] for row in results),
        'wall_seconds': time.monotonic() - started, 'validation_only': True, 'optimizer_admission': False,
        'actual_six_iteration_completion': manifest['actual_six_iteration_completion'],
        'budget_amendment': {'path': str(v.AMENDMENT), 'sha256': c.sha(v.AMENDMENT)}}
    parent.p.create(path.parent / 'result.json', result)
    print(source.json.dumps({key: result[key] for key in ('status', 'planned_attempts', 'terminal_attempts')}), flush=True)


if __name__ == '__main__': main()
