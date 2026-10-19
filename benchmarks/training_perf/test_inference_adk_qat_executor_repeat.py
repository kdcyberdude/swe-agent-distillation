import copy
import pytest
from inference_adk_qat_executor_repeat import compare_repeat
from test_inference_adk_qat_executor_witness import phases


def test_native_repeat_reports_both_equality_and_a_changed_native_answer():
    original=phases()[0];repeated=copy.deepcopy(original)
    assert compare_repeat(original,repeated)['native_repeat_exact']
    repeated['responses'][-1]['output_token_ids']=[6]
    assert not compare_repeat(original,repeated)['native_repeat_exact']


@pytest.mark.parametrize('field,value',[('executor_backend','uni'),('GPU_UUID','other'),('requests_sha256','other')])
def test_repeat_rejects_a_changed_control(field,value):
    original=phases()[0];repeated=copy.deepcopy(original);repeated[field]=value
    with pytest.raises(ValueError):compare_repeat(original,repeated)
