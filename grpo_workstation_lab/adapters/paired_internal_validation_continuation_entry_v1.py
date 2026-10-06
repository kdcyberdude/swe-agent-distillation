"""Owner-bound six unstarted attempts; combine original saved 0/2 exactly once."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from types import FunctionType
import paired_internal_validation_entry_v2 as original
import paired_internal_validation_continuation_common_v1 as v
from paired_internal_validation_exact8_cleanup_v1 import AttemptDockerCleanup

c, parent, source = original.c, original.parent, original.source
validate_episode, paired_summary = original.validate_episode, original.paired_summary
run_attempt = FunctionType(original.run_attempt.__code__, {**original.run_attempt.__globals__,
    'AttemptDockerCleanup': AttemptDockerCleanup, 'validate_episode': validate_episode})


def run_waves(manifest, deadline, attempt=run_attempt):
    results = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for wave in v.REMAINING_WAVES:
            def run(index):
                row = manifest['episodes'][index]
                c.require(index in v.REMAINING and not Path(row['output_directory']).exists(),
                    'Only unstarted original attempts; no retry')
                local = {**manifest, 'binding': manifest['policy_bindings'][row['arm']],
                    'legacy_development_exposure_preserved': row['legacy_development_exposure_preserved']}
                result = attempt(row, local, deadline)
                return {**result, 'arm': row['arm'], 'task_number': row['task_number'], 'instance_id': row['instance_id']}
            results.extend(pool.map(run, wave))
    return sorted(results, key=lambda row: row['rollout_index'])


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--manifest', type=Path, required=True)
    path = parser.parse_args().manifest.resolve(); manifest = v.manifest_gate(c.load(path))
    FunctionType(source.owner_gate.__code__, {**source.owner_gate.__globals__, 'UNIT': manifest['unit']})(path.parent)
    parent.parent.verify_pins(manifest['source_sha256']); v.paired_bindings(manifest['policy_bindings'])
    bounds = c.load(path.parent / 'parent_episode_effective_bounds_v1.json')
    c.require(bounds['process_MemoryMax_bytes'] == 4294967296 and bounds['Docker_memory_limit_bytes'] == 8589934592
        and bounds['Docker_slots'] == 2, 'Original 4GiB controller and two 8GiB Docker slots required')
    started = time.monotonic(); saved = v.recovery_gate(manifest['saved_attempt_recovery'])
    fresh = run_waves(manifest, started + v.TIMEOUT - 120)
    results = sorted(saved + fresh, key=lambda row: row['rollout_index'])
    c.require([row['rollout_index'] for row in results] == list(range(8)), 'All eight original attempts exactly once')
    result = {'kind': 'paired_internal_validation_v1', **paired_summary(results),
        'episodes': [{key: value for key, value in row.items() if key != 'all_agent_cases'} for row in results],
        'planned_attempts': 8, 'terminal_attempts': len(results), 'retry_count': 0,
        'failure_attempts_including_unresolved': sum(row['failure_counted'] for row in results),
        'wall_seconds': time.monotonic() - started, 'validation_only': True, 'optimizer_admission': False,
        'actual_six_iteration_completion': manifest['actual_six_iteration_completion'],
        'budget_amendment': manifest['budget_amendment'],
        'continuation_budget_amendment': manifest['continuation_budget_amendment'],
        'saved_attempt_recovery': manifest['saved_attempt_recovery'], 'saved_attempts': list(v.SAVED),
        'new_attempts': list(v.REMAINING), 'original_collector_failure':
            v.checked(manifest['saved_attempt_recovery'])['original_collector_failure']}
    parent.p.create(path.parent / 'result.json', result)
    print(source.json.dumps({key: result[key] for key in ('status', 'planned_attempts', 'terminal_attempts')}), flush=True)


if __name__ == '__main__': main()
