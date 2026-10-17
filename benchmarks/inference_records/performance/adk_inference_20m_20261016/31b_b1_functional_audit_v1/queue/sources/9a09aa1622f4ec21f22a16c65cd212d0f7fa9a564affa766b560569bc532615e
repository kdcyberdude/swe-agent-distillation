import copy
import json

import pytest

from inference_adk_31b_reference_screen import contract,sha,native


def test_original_pp6_seed_caps_gpu_order_and_weight_metadata_are_required(tmp_path):
    model=tmp_path/'gemma-4-31b-it-qat-w4a16-ct';model.mkdir();(model/'config.json').write_text('{}')
    weight=model/'part.safetensors';weight.write_bytes(b'original')
    cases=tmp_path/'cases.json';rows=[dict(dataset=k,dataset_index_zero_based=i,prompt_token_ids=[2,3],
        sampling=dict(temperature=0.,seed=42,max_tokens=cap)) for k,i,cap in [('gsm8k',831,512),('humaneval',130,1024)]]
    cases.write_text(json.dumps(dict(cases=rows,source_sha256={})))
    provenance=tmp_path/'provenance.json';provenance.write_text(json.dumps(dict(config=dict(model=str(model),seed=42,
        tensor_parallel_size=1,pipeline_parallel_size=6),CUDA_VISIBLE_DEVICES=','.join(native.UUIDS),
        model_config_sha256=sha(model/'config.json'),weights=[dict(name=weight.name,bytes=weight.stat().st_size,mtime_ns=weight.stat().st_mtime_ns)])))
    spec=dict(known_cases=str(cases),known_cases_sha256=sha(cases),reference_provenance=str(provenance),
        reference_provenance_sha256=sha(provenance),serving_gpu_uuids=list(native.UUIDS),overrides=dict(
            model='gemma-4-31b-it-qat-w4a16-ct',model_dir=str(model),tensor_parallel=1,pipeline_parallel=6,
            data_parallel=1,gpu_memory_utilization=.8,context_length=32768,vllm_extra_args=['--seed','42','--no-enable-prefix-caching']))
    assert len(contract(spec))==2
    for change in ('TP2','seed','eager','GPU_order','model'):
        wrong=copy.deepcopy(spec)
        if change=='TP2':wrong['overrides']['tensor_parallel']=2
        elif change=='seed':wrong['overrides']['vllm_extra_args'][1]='0'
        elif change=='eager':wrong['overrides']['vllm_extra_args'].append('--enforce-eager')
        elif change=='GPU_order':wrong['serving_gpu_uuids'].reverse()
        else:wrong['overrides']['model_dir']='/another/model'
        with pytest.raises(ValueError):contract(wrong)
    rows[0]['sampling']['max_tokens']=513;cases.write_text(json.dumps(dict(cases=rows,source_sha256={})));spec['known_cases_sha256']=sha(cases)
    with pytest.raises(ValueError):contract(spec)
    rows[0]['sampling']['max_tokens']=512;cases.write_text(json.dumps(dict(cases=rows,source_sha256={})));spec['known_cases_sha256']=sha(cases)
    weight.write_bytes(b'changed weights')
    with pytest.raises(ValueError):contract(spec)
