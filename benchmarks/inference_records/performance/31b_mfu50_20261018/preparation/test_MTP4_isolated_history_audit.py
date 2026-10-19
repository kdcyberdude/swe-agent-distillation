import pytest

from MTP4_isolated_history_work_audit import PHASES, geometry


@pytest.mark.parametrize('fault', [None, 'decode_exceeds_five', 'wrong_selector', 'different_prefill'])
def test_geometry_preserves_original_chunks_and_bounds_speculative_decode(fault):
    responses, steps = [], []
    for phase in PHASES:
        for session in range(6):
            key = phase+str(session)
            responses.append(dict(phase=phase, session=session, reply=dict(id=key)))
            chunks = [1023, 4] if fault == 'different_prefill' and phase == 'isolated6' else [1024, 3]
            for n in chunks+[6 if fault == 'decode_exceeds_five' else 5]:
                steps.append(dict(phase=phase, isolated=False if fault == 'wrong_selector' else phase == 'isolated6',
                    speculative=True, pipeline_batches=7, token_budget=1024, total_tokens=n,
                    scheduled={key+'-0-CPU':n}))
    if fault in ('decode_exceeds_five', 'wrong_selector'):
        with pytest.raises(AssertionError): geometry([[1]*1027]*6, responses, steps)
    else:
        assert geometry([[1]*1027]*6, responses, steps)['verified'] == (fault is None)
