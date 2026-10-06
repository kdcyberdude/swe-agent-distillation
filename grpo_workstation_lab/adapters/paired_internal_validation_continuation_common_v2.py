"""Same fixed continuation with its actual remaining-owner admission budget."""
import copy
from pathlib import Path
import paired_internal_validation_continuation_common_v1 as _continuation_common_source
globals().update({name: value for name, value in vars(_continuation_common_source).items() if not name.startswith('__')})
CAPTURE = LAB / 'adapters/paired_internal_validation_continuation_capture_v2.py'
AMENDMENT_CONTINUATION_V2 = LAB / 'orchestration/paired_internal_validation_continuation_budget_v2.json'


def manifest_gate(manifest):
    timeout = manifest['resource_request']['timeout_seconds']
    require(type(timeout) is int and 120 <= timeout <= 7500
        and manifest['continuation_dynamic_budget_amendment'] == {'path': str(AMENDMENT_CONTINUATION_V2),
            'sha256': sha(AMENDMENT_CONTINUATION_V2)}, 'Exact bounded remaining-owner budget required')
    expected = copy.deepcopy(_continuation_common_source.old_manifest()['episodes'])
    for row in expected: row['argv'][1] = str(CAPTURE)
    require(manifest['episodes'] == expected, 'Only exact new capture path may change')
    normalized = copy.deepcopy(manifest); normalized['resource_request']['timeout_seconds'] = 7500
    for row in normalized['episodes']: row['argv'][1] = str(_continuation_common_source.CAPTURE)
    _continuation_common_source.manifest_gate(normalized)
    if 'actual_remaining_original_owner_windows' in manifest:
        require(all(window['remaining_seconds'] >= timeout + 120
            and window['runtime_property_changed'] is False
            for window in manifest['actual_remaining_original_owner_windows'].values()),
            'Actual parent budget plus120s reserve must fit every unchanged serving owner')
    return manifest
