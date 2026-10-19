import copy
import pytest

from inference_adk_qat_mixed_full_inproc_witness import validate_inproc
from test_inference_adk_qat_mixed_full_witness import phases


def test_actual_inproc_clients_and_original_strict_output_gate_are_required():
    control, candidate = phases()
    control['engine_core_client'] = candidate['engine_core_client'] = 'InprocClient'
    result = dict(control=control, candidate=candidate)
    assert validate_inproc(result)['passed']
    changed = copy.deepcopy(result)
    changed['candidate']['responses'][0]['output_token_ids'] = [6]
    assert not validate_inproc(changed)['passed']
    changed = copy.deepcopy(result)
    changed['candidate']['engine_core_client'] = 'SyncMPClient'
    with pytest.raises(ValueError):
        validate_inproc(changed)
