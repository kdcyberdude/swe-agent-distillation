import pytest

from audit_CPU_feedback_history import geometry, transport_proof


def test_independent_transport_proof_rejects_a_missing_receiver_consumption():
    changes = []
    for phase, enabled, sent in (('serial_before', False, 0), ('isolated6', True, 0), ('serial_after', False, 9)):
        rows = [dict(rank=i, handler='CPUFeedbackHandler', enabled=enabled, pending_cpu_receives=0,
            counts=dict(cpu_sent=sent if i == 5 else 0, cpu_received=sent if i < 5 else 0,
                cpu_consumed=sent if i < 5 else 0, native_sent=7 if i == 5 else 0,
                native_received=7 if i < 5 else 0)) for i in range(6)]
        changes.append(dict(phase=phase, results=rows))
    assert transport_proof(changes)['CPU_transfers'] == 9
    changes[-1]['results'][3]['counts']['cpu_consumed'] = 8
    with pytest.raises(AssertionError): transport_proof(changes)


def test_independent_geometry_rejects_changed_prompt_chunks_without_false_success():
    prompts, responses, steps = [[1, 2]]*6, [], []
    for phase in ('serial_before', 'isolated6', 'serial_after'):
        for i in range(6):
            identity = phase+str(i)
            responses.append(dict(phase=phase, session=i, reply=dict(id=identity)))
            steps.append(dict(phase=phase, isolated=False, pipeline_batches=7, token_budget=1024,
                total_tokens=2, scheduled={identity+'-0-test':2}))
    assert geometry(prompts, responses, steps)['verified']
    changed = steps.pop(6)
    key = next(iter(changed['scheduled']))
    steps.extend([changed|dict(total_tokens=1, scheduled={key:1})]*2)
    assert not geometry(prompts, responses, steps)['verified']
