import json
import sys

import pytest

from inference_adk_qat_spec_compatibility import read_request


def test_request_keeps_only_original_prompt_ids_and_source_identity(tmp_path):
    row=dict(instance_id='fastapi_5077',call_id=17,prompt_token_ids=[1]*8192,
        output_token_ids=[999],answer='private',test='private')
    path=tmp_path/'prompt.json';path.write_text(json.dumps(row))
    assert read_request(path)=={k:row[k] for k in ('instance_id','call_id','prompt_token_ids')}
    assert 'torch' not in sys.modules


@pytest.mark.parametrize('ids', [[1]*8191,[1]*32641,[1]*8191+[-1],[1]*8191+[True]])
def test_request_rejects_changed_ids_or_an_unsafe_combined_context(tmp_path,ids):
    path=tmp_path/'prompt.json';path.write_text(json.dumps(dict(instance_id='fixture',call_id=1,prompt_token_ids=ids)))
    with pytest.raises(ValueError,match='integer IDs'):
        read_request(path)
