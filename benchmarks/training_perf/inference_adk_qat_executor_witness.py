"""Compare native mp/uni launch policies on the same retained actor input."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from inference_adk_qat_attention_probe import run,sha,validate_device_identity
from inference_adk_qat_prefill_model_witness import CASES,compare
from inference_adk_qat_spec_compatibility import CHECKPOINT_SHA,CONFIG_SHA,read_request


def compare_phases(control,candidate):
    for value,backend in [(control,'mp'),(candidate,'uni')]:
        if (value['executor_backend']!=backend or value['checkpoint_sha256']!=CHECKPOINT_SHA
                or value['config_sha256']!=CONFIG_SHA or value['native_runner']!='V2'
                or not value['async_scheduling'] or value['graph_mode'] in ('NONE','AUTO')
                or not value['policy']['installed'] or value['GPU_UUID']!=control['GPU_UUID']
                or value['requests_sha256']!=control['requests_sha256']):
            raise ValueError('Actual executor/model/input/graph contract differs')
        rows=value['responses']
        if not any(r['cached_tokens']==0 for r in rows[:4]) or rows[-1]['cached_tokens']<=0:
            raise ValueError('Require actual uncached and cached request coverage')
    return compare(control['responses'],candidate['responses'])


def phase(capture,reference,output,backend):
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
        async_scheduling=True,disable_log_stats=False,distributed_executor_backend=backend,
        worker_extension_cls='inference_adk_qat_local2d.Local2DWorkerExtension')
    try:
        config=llm.llm_engine.vllm_config
        assert config.use_v2_model_runner and config.speculative_config is None
        assert config.parallel_config.distributed_executor_backend==backend
        assert not config.model_config.enforce_eager and config.scheduler_config.async_scheduling
        assert config.model_config.dtype==torch.bfloat16 and not config.cache_config.kv_sharing_fast_prefill
        mode=getattr(config.compilation_config.cudagraph_mode,'name','NONE');assert mode not in ('NONE','AUTO')
        validate_device_identity(torch.cuda.get_device_properties(0),visible)
        policy=llm.collective_rpc('local_attention_policy',timeout=20)
        assert len(policy)==1 and policy[0]['installed'];assert llm.reset_prefix_cache()
        responses=[]
        for cases in (CASES[:4],CASES[4:]):
            params=[SamplingParams(temperature=temp,top_p=p,seed=42,max_tokens=cap) for name,cap,temp,p in cases]
            replies=llm.generate([dict(prompt_token_ids=row['prompt_token_ids']) for _ in cases],params,use_tqdm=False)
            assert len(replies)==len(cases)
            for reply,case,param in zip(replies,cases,params,strict=True):
                assert reply.prompt_token_ids==row['prompt_token_ids'];choice=reply.outputs[0]
                responses.append(dict(case=case[0],cap=param.max_tokens,temperature=param.temperature,
                    top_p=param.top_p,seed=param.seed,prompt_tokens=len(reply.prompt_token_ids),
                    cached_tokens=reply.num_cached_tokens,output_token_ids=list(choice.token_ids),finish_reason=choice.finish_reason))
            (output/'responses.json').write_text(json.dumps(responses,indent=2)+'\n')
        result=dict(executor_backend=backend,GPU_UUID=visible,requests_sha256=settings['requests_sha256'],
            checkpoint_sha256=CHECKPOINT_SHA,config_sha256=CONFIG_SHA,native_runner='V2',
            graph_mode=mode,async_scheduling=True,policy=policy[0],responses=responses)
        (output/'phase.json').write_text(json.dumps(result,indent=2)+'\n')
    finally:llm.llm_engine.engine_core.shutdown(timeout=10)


def worker(capture,reference,output):
    output.mkdir(exist_ok=False)
    for backend in ('mp','uni'):
        subprocess.run([sys.executable,str(Path(__file__)),'--worker','--phase',backend,
            '--capture',str(capture),'--reference',str(reference),'--output',str(output/backend)],check=True,timeout=175)
    control=json.loads((output/'mp/phase.json').read_text());candidate=json.loads((output/'uni/phase.json').read_text())
    result=compare_phases(control,candidate)
    result.update(GPU_UUID=control['GPU_UUID'],control=control,candidate=candidate,
        scope='Five nativeV2 graph-enabled async calls per separate mp/uni engine on one original actor input; original QAT/BF16/local2D. First cold-batch request uncached, later prefix sharing recorded. No DP6/HTTP/tools, task accuracy, performance or MFU qualification.')
    (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['passed']:raise RuntimeError('Executor emitted IDs/stop reasons differ')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--phase',choices=['mp','uni']);parser.add_argument('--spec',type=Path)
    parser.add_argument('--capture',type=Path);parser.add_argument('--reference',type=Path)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.worker and args.phase:phase(args.capture,args.reference,args.output,args.phase)
    elif args.worker:worker(args.capture,args.reference,args.output)
    else:run(json.loads(args.spec.read_text()),args.output,projection=True,worker_script=Path(__file__).name)
