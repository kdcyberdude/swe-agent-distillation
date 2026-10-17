import copy

import pytest

from inference_e2b_offline_control import INDICES,UUID,validate_inputs


def test_offline_control_rejects_changed_batch_precision_gpu_and_stopping_capacity():
    config=dict(model='/models/gemma-4-E2B-it',dtype='bfloat16',kv_cache_dtype='auto',max_model_len=32768,
        max_num_seqs=6,max_num_batched_tokens=2048,gpu_memory_utilization=.8,language_model_only=True,
        enable_prefix_caching=False,seed=42,disable_log_stats=False,tensor_parallel_size=1,
        pipeline_parallel_size=1,kv_sharing_fast_prefill=False)
    data=dict(config=config,gpu_uuid=UUID,requests=[dict(dataset='gsm8k',index=i,prompt_token_ids=[2,10]) for i in INDICES])
    validate_inputs(data)
    for change in ('batch_order','missing','precision','APC','eager','gpu','capacity'):
        wrong=copy.deepcopy(data)
        if change=='batch_order':wrong['requests'].reverse()
        elif change=='missing':wrong['requests'].pop()
        elif change=='precision':wrong['config']['dtype']='float16'
        elif change=='APC':wrong['config']['enable_prefix_caching']=True
        elif change=='eager':wrong['config']['enforce_eager']=True
        elif change=='gpu':wrong['gpu_uuid']='GPU-other'
        else:wrong['requests'][0]['prompt_token_ids']=[2]*32768
        with pytest.raises(ValueError):validate_inputs(wrong)
