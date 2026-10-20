"""Matched native V2 QAT calls before any full ADK M32 performance claim."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from inference_adk_qat_attention_probe import run,sha,validate_device_identity
from inference_adk_qat_spec_compatibility import CHECKPOINT_SHA,CONFIG_SHA,read_request

CASES=[('cold128',128,0.,1.),('cold1',1,0.,1.),('cold2',2,0.,1.),
       ('cold17',17,0.,1.),('cached_sample128',128,.2,.95)]


def compare(control,candidate):
    for rows in (control,candidate):
        if len(rows)!=len(CASES) or [r['case'] for r in rows]!=[c[0] for c in CASES]:
            raise ValueError('Require all uniquely ordered matched cases')
        for row,(name,cap,temp,top_p) in zip(rows,CASES,strict=True):
            ids=row['output_token_ids']
            if (row['cap']!=cap or row['temperature']!=temp or row['top_p']!=top_p or row['seed']!=42
                    or not 0<len(ids)<=cap or any(type(t) is not int or t<0 for t in ids)
                    or not 8192<=row['prompt_tokens']<=32768-cap
                    or not 0<=row['cached_tokens']<=row['prompt_tokens']
                    or row['finish_reason'] not in ('length','stop')):
                raise ValueError('Invalid actual native request/output contract')
    equal=[a['output_token_ids']==b['output_token_ids'] and a['finish_reason']==b['finish_reason']
           and a['prompt_tokens']==b['prompt_tokens'] for a,b in zip(control,candidate,strict=True)]
    return dict(passed=all(equal),matched_cases=len(equal),emitted_ID_and_stop_equality=equal)


def worker(capture,reference,output):
    settings=json.loads((reference/'witness.json').read_text());requests=capture/settings['requests_file']
    model=Path('/model');visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not visible.startswith('GPU-') or ',' in visible:raise ValueError('Require one admitted GPU UUID')
    if sha(requests)!=settings['requests_sha256'] or sha(model/'config.json')!=CONFIG_SHA or sha(model/'model.safetensors')!=CHECKPOINT_SHA:
        raise ValueError('Original QAT checkpoint or actor input changed')
    row=read_request(requests);output.mkdir(exist_ok=False)
    import torch
    from vllm import LLM,SamplingParams
    llm=LLM(model=str(model),dtype='bfloat16',seed=42,tensor_parallel_size=1,
        max_model_len=32768,max_num_seqs=12,max_num_batched_tokens=8192,
        language_model_only=True,gpu_memory_utilization=.65,enable_chunked_prefill=True,
        enable_prefix_caching=True,enforce_eager=False,skip_tokenizer_init=True,
        async_scheduling=True,disable_log_stats=False,
        worker_extension_cls='inference_adk_qat_prefill_worker.PrefillReuseWorkerExtension')
    try:
        config=llm.llm_engine.vllm_config
        assert config.use_v2_model_runner and config.speculative_config is None
        assert not config.model_config.enforce_eager and config.scheduler_config.async_scheduling
        assert config.model_config.dtype==torch.bfloat16 and not config.cache_config.kv_sharing_fast_prefill
        assert getattr(config.compilation_config.cudagraph_mode,'name','NONE') not in ('NONE','AUTO')
        phases={};policies={}
        for phase,enabled in [('control',False),('candidate',True)]:
            states=llm.collective_rpc('set_prefill_attention_policy',timeout=20,args=(enabled,))
            assert len(states)==1 and states[0]['installed'] and states[0]['enabled']==enabled
            prop=SimpleNamespace(uuid=states[0]['actual_UUID'],major=states[0]['capability'][0],minor=states[0]['capability'][1])
            validate_device_identity(prop,visible)
            assert llm.reset_prefix_cache()
            responses=[]
            for cases in (CASES[:4],CASES[4:]):
                parameters=[SamplingParams(temperature=temp,top_p=p,seed=42,max_tokens=cap) for name,cap,temp,p in cases]
                replies=llm.generate([dict(prompt_token_ids=row['prompt_token_ids']) for _ in cases],parameters,use_tqdm=False)
                assert len(replies)==len(cases)
                for reply,case,param in zip(replies,cases,parameters,strict=True):
                    assert reply.prompt_token_ids==row['prompt_token_ids']
                    choice=reply.outputs[0]
                    responses.append(dict(case=case[0],cap=param.max_tokens,temperature=param.temperature,
                        top_p=param.top_p,seed=param.seed,prompt_tokens=len(reply.prompt_token_ids),
                        cached_tokens=reply.num_cached_tokens,output_token_ids=list(choice.token_ids),finish_reason=choice.finish_reason))
                (output/(phase+'_responses.json')).write_text(json.dumps(responses,indent=2)+'\n')
            assert any(r['cached_tokens']==0 for r in responses[:4]) and responses[-1]['cached_tokens']>0
            states=llm.collective_rpc('prefill_attention_policy',timeout=20)
            assert len(states)==1 and states[0]['installed'] and states[0]['enabled']==enabled
            assert (states[0]['selected_calls']>0)==enabled
            phases[phase]=responses;policies[phase]=states[0]
        result=compare(phases['control'],phases['candidate'])
        result.update(GPU_UUID=visible,policies=policies,instance_id=row['instance_id'],call_id=row['call_id'],
            requests_sha256=settings['requests_sha256'],prompt_tokens=len(row['prompt_token_ids']),
            native_runner='V2',graph_mode=str(config.compilation_config.cudagraph_mode),async_scheduling=True,
            checkpoint_sha256=CHECKPOINT_SHA,config_sha256=CONFIG_SHA,
            scope='One original ADK actor input, same engine/native weights and local2D policy. '
            'Four cold-batch greedy caps128/1/2/17 and one cached sampled128 cap per phase,seed42. '
            'Prefix cache reset between phases; actual M32 invocations required. Graph-enabled nativeV2/async, '
            'not a physical graph-replay trace. No HTTP/DP6, compaction, task accuracy, throughput or MFU qualification.')
        (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')
        if not result['passed']:raise RuntimeError('Matched native emitted IDs/stop reasons differ')
    finally:llm.llm_engine.engine_core.shutdown(timeout=10)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--spec',type=Path);parser.add_argument('--capture',type=Path)
    parser.add_argument('--reference',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.worker:worker(args.capture,args.reference,args.output)
    else:run(json.loads(args.spec.read_text()),args.output,projection=True,worker_script=Path(__file__).name)
