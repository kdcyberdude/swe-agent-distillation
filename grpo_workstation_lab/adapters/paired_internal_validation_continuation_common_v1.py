"""Exact original paired plan, saved 0/2 plus the six unstarted attempts."""
import copy
from pathlib import Path
import paired_internal_validation_common_v2 as original
import paired_internal_validation_exact8_cleanup_v1 as cleanup

for _name, _value in original.__dict__.items():
    if not _name.startswith('__'): globals()[_name] = _value
OLD_MANIFEST, OLD_SHA = cleanup.OLD_MANIFEST, cleanup.OLD_SHA
ID = 'PAIRINTERNALFINALBOOT3B'
SAVED, REMAINING = (0, 2), (1, 3, 4, 5, 6, 7)
REMAINING_WAVES = ((1, 3), (4, 6), (5, 7))
TIMEOUT = 7500
CAPTURE = LAB / 'adapters/paired_internal_validation_continuation_capture_v1.py'
RECOVERY_PATH = LAB / 'experiments/PAIRINTERNALFINALBOOT3A/root_recovered_saved_attempts_0_2_v1.json'
AMENDMENT_CONTINUATION = LAB / 'orchestration/paired_internal_validation_continuation_budget_v1.json'


def old_manifest():
    require(sha(OLD_MANIFEST) == OLD_SHA, 'Exact failed original manifest required')
    return original.manifest_gate(load(OLD_MANIFEST))


def recovery_gate(spec):
    require(Path(spec['path']) == RECOVERY_PATH, 'Exact saved 0/2 recovery path required')
    recovered = checked(spec)
    require(recovered['kind'] == 'paired_internal_saved_0_2_recovery_v1' and recovered['status'] == 'pass'
        and recovered['generation_calls'] == recovered['retry_count'] == 0
        and recovered['outcomes_preserved'] is True
        and recovered['original_manifest'] == {'path': str(OLD_MANIFEST), 'sha256': OLD_SHA}
        and [row['attempt_index'] for row in recovered['saved_attempts']] == list(SAVED),
        'Both exact saved attempts must be recovered without generation')
    episodes = old_manifest()['episodes']; rows = []
    for saved in recovered['saved_attempts']:
        row = checked(saved['result']); expected = episodes[saved['attempt_index']]
        require(row['status'] == 'complete' and row['rollout_index'] == expected['attempt_index']
            and all(row[key] == expected[key] for key in ('arm', 'task_number', 'instance_id', 'seed', 'output_directory'))
            and row['recovered_without_generation'] is True and row['Docker_cleanup_verified'] is True
            and row['all_calls_strict_current_verified'] is True and row['validation_only'] is True
            and row['reward'] == int(row['resolved']) and row['failure_counted'] == (not row['resolved'])
            and checked(row['recovery_Docker_cleanup'])['reconciled'] is True,
            'Saved original outcomes, identities and strict checks required')
        rows.append(row)
    return rows


def manifest_gate(manifest):
    require(manifest['id'] == ID and manifest['unit'] == 'grpo-lab-pairinternalfinalboot3b.service'
        and manifest['resource_request']['artifact_root'] == str(LAB / 'experiments' / ID)
        and manifest['resource_request']['timeout_seconds'] == TIMEOUT
        and manifest['remaining_attempt_indices'] == list(REMAINING)
        and manifest['remaining_waves'] == [list(wave) for wave in REMAINING_WAVES]
        and manifest['saved_attempt_indices'] == list(SAVED), 'Exact bounded continuation required')
    old = old_manifest()
    expected = copy.deepcopy(old['episodes'])
    for row in expected: row['argv'][1] = str(CAPTURE)
    require(manifest['episodes'] == expected and manifest['policy_bindings'] == old['policy_bindings']
        and manifest['native_qualifications'] == old['native_qualifications']
        and manifest['actual_six_iteration_completion'] == old['actual_six_iteration_completion']
        and manifest['first_actual_cycle'] == old['first_actual_cycle'],
        'Original eight paths/order/seeds/arms/source bindings and budgets must remain fixed')
    require(manifest['continuation_budget_amendment'] == {'path': str(AMENDMENT_CONTINUATION),
        'sha256': sha(AMENDMENT_CONTINUATION)}, 'Explicit three-wave continuation budget required')
    normalized = copy.deepcopy(manifest); normalized['resource_request']['timeout_seconds'] = 9900
    for row in normalized['episodes']: row['argv'][1] = str(LAB / 'adapters/paired_internal_validation_capture_v2.py')
    original.manifest_gate(normalized)
    recovery_gate(manifest['saved_attempt_recovery'])
    return manifest
