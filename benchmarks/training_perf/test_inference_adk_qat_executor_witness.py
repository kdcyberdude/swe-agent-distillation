import copy
import pytest
from inference_adk_qat_executor_witness import compare_phases,CHECKPOINT_SHA,CONFIG_SHA
from test_inference_adk_qat_prefill_model_witness import replies


def phases():
    control=dict(executor_backend='mp',checkpoint_sha256=CHECKPOINT_SHA,config_sha256=CONFIG_SHA,
        native_runner='V2',async_scheduling=True,graph_mode='FULL_AND_PIECEWISE',
        policy=dict(installed=True),GPU_UUID='GPU-original',requests_sha256='input',responses=replies())
    control['responses'][-1]['cached_tokens']=12096
    candidate=copy.deepcopy(control);candidate['executor_backend']='uni'
    return control,candidate


def test_same_outputs_on_distinct_actual_executors_pass_and_changed_answer_fails():
    control,candidate=phases();assert compare_phases(control,candidate)['passed']
    candidate['responses'][-1]['output_token_ids']=[6]
    assert not compare_phases(control,candidate)['passed']


@pytest.mark.parametrize('change',['same_backend','checkpoint','input','device','cache','graph','async'])
def test_executor_contract_mismatch_is_rejected(change):
    control,candidate=phases()
    if change=='same_backend':candidate['executor_backend']='mp'
    elif change=='checkpoint':candidate['checkpoint_sha256']='changed'
    elif change=='input':candidate['requests_sha256']='changed'
    elif change=='device':candidate['GPU_UUID']='GPU-other'
    elif change=='cache':candidate['responses'][-1]['cached_tokens']=0
    elif change=='graph':candidate['graph_mode']='NONE'
    else:candidate['async_scheduling']=False
    with pytest.raises(ValueError):compare_phases(control,candidate)
