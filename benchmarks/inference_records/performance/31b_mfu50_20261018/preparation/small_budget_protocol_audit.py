"""All three frozen phases use CPU feedback; native queue protocol unchanged."""
import json

from MTP4_pairs_CPU_protocol_audit_v2 import protocol


def audit_protocol(run):
    changes=json.loads((run/'feedback_mode_changes.json').read_text())
    assert [r['phase'] for r in changes]==['serial_before','isolated6','serial_after']
    assert [r['token_budget'] for r in changes]==[1024,256,1024]
    assert all(r['enabled'] is True for change in changes for r in change['results'])
    frozen=protocol(changes[1]['results'],changes[2]['results'])
    before,after=[json.loads((run/'native_cpu_feedback'/(edge+'.json')).read_text()) for edge in ('before','after')]
    assert all(r['enabled'] is True for r in before) and all(r['enabled'] is False for r in after)
    return dict(frozen=frozen,native=protocol(before,after))
