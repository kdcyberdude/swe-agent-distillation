"""Bounded actual-operand capture in native MTP2; no output-equality retry."""
import argparse
import json
import os
from pathlib import Path

from inference_adk_flops import coefficients
from inference_adk_qat_attention_probe import run,sha,validate_device_identity
from inference_adk_qat_mtp_compatibility import validate_runtime
from inference_adk_qat_mtp_positions_witness import active_view
from inference_adk_qat_spec_compatibility import CHECKPOINT_SHA,CONFIG_SHA,read_request
from inference_adk_qat_spec_witness import INPUT_PROCESSOR_SHA,reconcile


def write(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')


def worker(capture,reference,output):
    settings=json.loads((reference/'witness.json').read_text())
    requests=capture/settings['requests_file']
    model,assistant=Path('/model'),reference/'assistant'
    assert sha(requests)==settings['requests_sha256']
    assert sha(model/'config.json')==CONFIG_SHA and sha(model/'model.safetensors')==CHECKPOINT_SHA
    assert all(sha(assistant/r['name'])==r['sha256'] for r in settings['assistant_files'])
    row=read_request(requests)
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    import torch
    import vllm
    from vllm import LLM,SamplingParams
    assert sha(Path(vllm.__file__).parent/'v1/engine/input_processor.py')==INPUT_PROCESSOR_SHA
    validate_device_identity(torch.cuda.get_device_properties(0),visible)
    output.mkdir(exist_ok=False)
    os.environ['VLLM_QAT_SPEC_WORK']=str(output/'step_work')
    os.environ['VLLM_Q3_ACTUAL_CAPTURE']=str(output/'attention_capture')
    llm = LLM(model=str(model), dtype='bfloat16', seed=42, tensor_parallel_size=1,
        max_model_len=32768, max_num_seqs=128, max_num_batched_tokens=8192,
        language_model_only=True, gpu_memory_utilization=.65, enable_chunked_prefill=True,
        enable_prefix_caching=True, enforce_eager=True, skip_tokenizer_init=True,
        async_scheduling=True, disable_log_stats=False, distributed_executor_backend='uni',
        worker_extension_cls='inference_adk_qat_query3_actual_worker.MtpQuery3ActualWorkerExtension',
        scheduler_cls='inference_adk_qat_mtp_scheduler.MtpObservedScheduler',
        speculative_config=dict(method='mtp', model=str(assistant), num_speculative_tokens=2,
            quantization=None, rejection_sample_method='standard'))
    responses=[]
    try:
        config=llm.llm_engine.vllm_config
        assert config.use_v2_model_runner and config.scheduler_config.async_scheduling
        assert config.model_config.dtype==torch.bfloat16 and not config.cache_config.kv_sharing_fast_prefill
        assert config.model_config.max_model_len==32768 and config.cache_config.enable_prefix_caching
        assert config.parallel_config.distributed_executor_backend=='uni'
        assert llm.collective_rpc('local_attention_policy',timeout=20)[0]['installed']
        for name,contexts,cap,ignore in (('warm',1,128,False),('capture',120,17,True)):
            params=SamplingParams(temperature=0.,top_p=1.,seed=42,max_tokens=cap,ignore_eos=ignore)
            replies=llm.generate([dict(prompt_token_ids=row['prompt_token_ids']) for _ in range(contexts)],params,use_tqdm=False)
            for index,reply in enumerate(replies):
                choice=reply.outputs[0];tokens=list(choice.token_ids)
                assert reply.prompt_token_ids==row['prompt_token_ids'] and 0<len(tokens)<=cap
                assert all(type(token) is int and token>=0 for token in tokens)
                assert choice.finish_reason in ('length','stop') and type(reply.num_cached_tokens) is int
                if ignore:assert len(tokens)==17 and choice.finish_reason=='length'
                responses.append(dict(case=name+'_'+str(index),request_id=reply.request_id,
                    prompt_tokens=len(row['prompt_token_ids']),output_token_ids=tokens,generated_tokens=len(tokens),
                    cached_tokens=reply.num_cached_tokens,finish_reason=choice.finish_reason,cap=cap,
                    temperature=0.,top_p=1.,seed=42,ignore_eos=ignore))
            write(output/'responses.json',responses)
        assert len(responses)==121 and responses[0]['cached_tokens']==0
        runtime=llm.collective_rpc('mtp_runtime',timeout=20)[0]
        validate_runtime(runtime,draft_tokens=2)
        policy=llm.collective_rpc('query3_attention_policy',timeout=20)[0]
        assert policy['installed'] and policy['enabled'] and policy['prefill_enabled']
        assert policy['selected_calls']>0 and int(policy['selected_context_counts'].get(120,policy['selected_context_counts'].get('120',0)))>0
        manifest=json.loads((output/'attention_capture/manifest.json').read_text())
        assert manifest['GPU_UUID']==visible and manifest['captured_contexts']==120
        assert all(manifest['own_graph_eager_words'].values())
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=10)
    source=Path(__file__).parent
    retained=active_view(output/'step_work',output/'active_step_work',
        sha(source/'inference_adk_qat_mtp_scheduler.py'),sha(source/'inference_adk_qat_spec_scheduler.py'),draft_tokens=2)
    accounting=reconcile(output/'active_step_work',responses,coefficients(json.loads((model/'config.json').read_text())))
    assert accounting['completed_requests']==121
    result=dict(passed=True,GPU_UUID=visible,checkpoint_sha256=CHECKPOINT_SHA,config_sha256=CONFIG_SHA,
        requests_sha256=settings['requests_sha256'],native_runner='V2',async_scheduling=True,
        draft_tokens=2,enforce_eager=True,runtime=runtime,policy=policy,responses=responses,
        reconciliation=accounting,retained_ledger=retained,capture_manifest_sha256=sha(output/'attention_capture/manifest.json'),
        model_token_witness_passed=False,task_quality_qualified=False,useful_MFU_qualified=False,
        scope='Actual-input capture only: one128-token native-path warm request and120greedy17-token '
              'diagnostic requests. Extra native/q3/graph kernel calls and capture waits are not '
              'serving performance evidence. No retry of the failed375-response token witness.')
    write(output/'results.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--spec',type=Path)
    parser.add_argument('--capture',type=Path)
    parser.add_argument('--reference',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.worker:worker(args.capture,args.reference,args.output)
    else:run(json.loads(args.spec.read_text()),args.output,projection=True,worker_script=Path(__file__).name)
