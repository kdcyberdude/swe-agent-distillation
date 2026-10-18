"""One original ADK prompt: native QAT/async/GPU-ngram compatibility, without MFU claims."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

CHECKPOINT_SHA='93177bfc1b53823f2e01c7cebc3b94f65d189e373a647d086112f614ba448ab9'
CONFIG_SHA='d1b2018bd9bd9459ce40b2998c0e32ab7df693053520cfbcdcf47a93cd4410d7'


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read_request(path):
    row=json.loads(path.read_text());ids=row['prompt_token_ids']
    if (not 8192<=len(ids)<=32768-128 or any(type(t) is not int or t<0 for t in ids)):
        raise ValueError('Require original long-context integer IDs with128 tokens remaining')
    return {key:row[key] for key in ('instance_id','call_id','prompt_token_ids')}


def run(model, requests, requests_sha, output):
    import torch
    from vllm import LLM, SamplingParams
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not visible.startswith('GPU-') or ',' in visible:raise ValueError('Require one explicit leased GPU UUID')
    if sha(requests)!=requests_sha or sha(model/'config.json')!=CONFIG_SHA or sha(model/'model.safetensors')!=CHECKPOINT_SHA:
        raise ValueError('Original QAT checkpoint or input bytes changed')
    row=read_request(requests);output.mkdir(parents=True,exist_ok=False)
    (output/'input.json').write_text(json.dumps(row)+'\n')
    llm=LLM(model=str(model),dtype='bfloat16',seed=42,tensor_parallel_size=1,
        max_model_len=32768,max_num_seqs=12,max_num_batched_tokens=8192,
        language_model_only=True,gpu_memory_utilization=.65,enable_chunked_prefill=True,
        enable_prefix_caching=True,enforce_eager=True,skip_tokenizer_init=True,
        async_scheduling=True,disable_log_stats=False,per_request_spec_decode_metrics='detailed',
        speculative_config=dict(method='ngram_gpu',num_speculative_tokens=4,prompt_lookup_min=2,prompt_lookup_max=5))
    try:
        config=llm.llm_engine.vllm_config
        assert config.scheduler_config.async_scheduling and config.speculative_config.method=='ngram_gpu'
        assert config.model_config.dtype==torch.bfloat16 and config.model_config.max_model_len==32768
        replies=llm.generate([dict(prompt_token_ids=row['prompt_token_ids'])],
            SamplingParams(temperature=0.,seed=42,max_tokens=128),use_tqdm=False)
        assert len(replies)==1 and replies[0].prompt_token_ids==row['prompt_token_ids']
        reply=replies[0].outputs[0];tokens=list(reply.token_ids)
        assert 0<len(tokens)<=128 and len(tokens)+len(row['prompt_token_ids'])<=32768
        metrics=reply.spec_decode_metrics.to_dict() if reply.spec_decode_metrics is not None else None
        if metrics is not None:
            accepted=metrics.get('per_step_accepted',[]);drafted=metrics.get('per_step_drafted',[])
            assert metrics['num_spec_tokens']==4 and len(metrics['acceptance_histogram'])==5
            assert len(accepted)==len(drafted)==sum(metrics['acceptance_histogram'])==metrics['num_spec_steps']
            assert sum(accepted)==metrics['num_accepted_draft_tokens'] and sum(drafted)==metrics['num_draft_tokens']
            assert all(0<=a<=d<=4 for a,d in zip(accepted,drafted))
        raw_metrics=[asdict(m) for m in llm.get_metrics() if 'spec_decode' in m.name]
        result=dict(GPU_UUID=visible,requests_sha256=requests_sha,input_tokens=len(row['prompt_token_ids']),
            output_token_ids=tokens,finish_reason=reply.finish_reason,spec_decode_metrics=metrics,
            aggregate_native_metrics=raw_metrics,async_scheduling=True,native_quantization=str(config.model_config.quantization),
            dtype=str(config.model_config.dtype),KV_dtype=config.cache_config.cache_dtype,
            checkpoint_sha256=CHECKPOINT_SHA,config_sha256=CONFIG_SHA,
            speculation_exercised=metrics is not None and metrics['num_spec_steps']>0,
            capture_type='speculative_compatibility_only',
            scope='One original actor prompt, greedy seed42/128-token natural-stop cap,12-sequence ceiling, '
            'native QAT/BF16/32K/async with four GPU-ngram drafts and no other model. Eager compatibility '
            'screen only; no CUDAgraph, multi-GPU/ADK performance, quality or useful MFU qualification. '
            'Raw native acceptance stats are retained separately from emitted tokens. The useful-FLOP '
            'observer still rejects speculation until accepted-position/rejected-work accounting is proven.')
        (output/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
        if not result['speculation_exercised']:raise RuntimeError('Native speculative verification was not exercised')
    finally:llm.llm_engine.engine_core.shutdown(timeout=10)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('model',type=Path)
    parser.add_argument('requests',type=Path);parser.add_argument('requests_sha')
    parser.add_argument('output',type=Path);args=parser.parse_args()
    run(args.model,args.requests,args.requests_sha,args.output)
