"""Add independent cacheA retention to the unchanged original18-response audit."""
import json

from prepare_partition import sha
from MTP4_isolated_history_work_audit import analyze_native as original_audit
from inference_adk_31b_mtp4_cache_control import seed_rows


def analyze_native(job, run, spec):
    report = original_audit(job, run, spec)
    assert spec['cache_control_phase'] == 'A1'
    records = json.loads((run/'cached_kernel_choices_after_history.json').read_text())
    actual = {r['relative']:r for r in records}
    expected = seed_rows(spec)
    assert len(actual) == len(records) == len(expected) == 130
    normalize = lambda v:{k:x for k,x in v.items() if k not in ('time_taken_ms','triton_cache_hash')}
    retained = []
    for row in expected:
        record = actual[row['relative']]
        path = run/row['relative']
        assert sha(path) == record['sha256'] and json.loads(path.read_text()) == record['value']
        retained.append(normalize(record['value']) == normalize(row['value']))
    report['cached_kernel_choices_retained'] = all(retained)
    report['qualified'] &= report['cached_kernel_choices_retained']
    return report
