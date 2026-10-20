"""Native target-only FP32-head/MTP2/M32 joint witness; no quality or MFU claim."""
import argparse
import json
import os
from pathlib import Path

from inference_adk_flops import coefficients
from inference_adk_qat_attention_probe import run, sha, validate_device_identity
from inference_adk_qat_mtp_compatibility import validate_runtime
from inference_adk_qat_mtp_positions_witness import active_view
from inference_adk_qat_prefill_model_witness import CASES
from inference_adk_qat_spec_compatibility import CHECKPOINT_SHA, CONFIG_SHA, read_request
from inference_adk_qat_spec_witness import INPUT_PROCESSOR_SHA, reconcile

HELPER_SHA = 'd52256e352eea28fdb64e2f2ddef3e52f88fb7858a6e4c576c97d612803d7e17'


def write(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')


def worker(capture,reference,output):
    settings = json.loads((reference/'witness.json').read_text())
    requests = capture/settings['requests_file']
    model,assistant = Path('/model'),reference/'assistant'
    if (sha(requests)!=settings['requests_sha256'] or sha(model/'config.json')!=CONFIG_SHA
            or sha(model/'model.safetensors')!=CHECKPOINT_SHA
            or any(sha(assistant/r['name'])!=r['sha256'] for r in settings['assistant_files'])):
        raise ValueError('Original target/input or verified assistant bytes changed')
    row = read_request(requests)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','')
    import torch
    import vllm
    from vllm import LLM,SamplingParams
    assert sha(Path(vllm.__file__).parent/'v1/engine/input_processor.py')==INPUT_PROCESSOR_SHA
    validate_device_identity(torch.cuda.get_device_properties(0),visible)
    output.mkdir(exist_ok=False)
    admission = json.loads((capture/'head_operation_admission.json').read_text())
    assert admission['operation']['independent_audit_complete'] and admission['operation']['numerical_candidate_passed']
    assert admission['Git']['passed'] and admission['Git']['commit']=='e2344645c6cd333a5bce086295576b57b99469d7'
    assert admission['head_weight_sha256']=='63c0d4c1f23b3d16d4bea008d1737660c5c5dca63fc0db335f8126f9085aff70'
    assert admission['weight_value_audit']['qualified_native_head_matches_checkpoint_head']
    assert admission['weight_value_audit']['qualified_native_head_matches_checkpoint_embedding']
    os.environ['VLLM_QAT_SPEC_WORK']=str(output/'step_work')
    llm = LLM(model=str(model),dtype='bfloat16',seed=42,tensor_parallel_size=1,
        hf_overrides={'head_dtype':'float32','text_config':{'head_dtype':'float32'}},
        max_model_len=32768,max_num_seqs=12,max_num_batched_tokens=8192,
        language_model_only=True,gpu_memory_utilization=.65,enable_chunked_prefill=True,
        enable_prefix_caching=True,enforce_eager=True,skip_tokenizer_init=True,
        async_scheduling=True,disable_log_stats=False,distributed_executor_backend='uni',
        worker_extension_cls='inference_adk_qat_head_route_worker_v3.HeadRouteWorkerExtension',
        scheduler_cls='inference_adk_qat_mtp_scheduler.MtpObservedScheduler',
        speculative_config=dict(method='mtp',model=str(assistant),num_speculative_tokens=2,
            quantization=None,rejection_sample_method='standard'))
    responses,phases = [],[]
    try:
        config = llm.llm_engine.vllm_config
        assert config.use_v2_model_runner and config.scheduler_config.async_scheduling
        assert config.model_config.dtype==torch.bfloat16 and not config.cache_config.kv_sharing_fast_prefill
        assert config.model_config.max_model_len==32768
        assert config.model_config.head_dtype==torch.float32
        assert config.model_config.hf_config.text_config.head_dtype=='float32'
        assert config.speculative_config.draft_model_config.head_dtype==torch.bfloat16
        assert config.parallel_config.distributed_executor_backend=='uni'
        assert llm.collective_rpc('local_attention_policy',timeout=20)[0]['installed']
        for name,enabled in (('native',False),('M32',True)):
            policy = llm.collective_rpc('set_prefill_attention_policy',timeout=20,args=(enabled,))[0]
            assert policy['installed'] and policy['enabled']==enabled and policy['helper_sha256']==HELPER_SHA
            assert policy['selected_calls']==0 and llm.reset_prefix_cache()
            started = llm.collective_rpc('head_route_runtime',timeout=20,args=(True,admission['head_weight_sha256']))[0]
            assert started['passed'] and started['observer_active']
            llm.collective_rpc('mtp_runtime',timeout=20,args=(True,))
            current = []
            for cases in (CASES[:4],CASES[4:]):
                params = [SamplingParams(temperature=temp,top_p=p,seed=42,max_tokens=cap)
                    for case,cap,temp,p in cases]
                replies = llm.generate([dict(prompt_token_ids=row['prompt_token_ids']) for _ in cases],
                    params,use_tqdm=False)
                for reply,case,param in zip(replies,cases,params,strict=True):
                    choice = reply.outputs[0]
                    tokens = list(choice.token_ids)
                    assert reply.prompt_token_ids==row['prompt_token_ids'] and 0<len(tokens)<=param.max_tokens
                    assert all(type(token) is int and token>=0 for token in tokens)
                    assert choice.finish_reason in ('length','stop') and type(reply.num_cached_tokens) is int
                    current.append(dict(phase=name,request_id=reply.request_id,generated_tokens=len(tokens),
                        case=case[0],cap=param.max_tokens,temperature=param.temperature,
                        top_p=param.top_p,seed=param.seed,prompt_tokens=len(row['prompt_token_ids']),
                        cached_tokens=reply.num_cached_tokens,output_token_ids=tokens,finish_reason=choice.finish_reason))
                write(output/(name+'_responses.json'),current)
            assert len(current)==5 and current[0]['cached_tokens']==0 and current[-1]['cached_tokens']>0
            runtime = llm.collective_rpc('mtp_runtime',timeout=20)[0]
            validate_runtime(runtime,draft_tokens=2)
            head_route = llm.collective_rpc('head_route_runtime',timeout=20,args=(False,admission['head_weight_sha256']))[0]
            assert head_route['passed'] and not head_route['observer_active']
            policy = llm.collective_rpc('prefill_attention_policy',timeout=20)[0]
            assert policy['installed'] and policy['enabled']==enabled and policy['helper_sha256']==HELPER_SHA
            assert policy['selected_calls']>0 if enabled else policy['selected_calls']==0
            phases.append(dict(name=name,enabled=enabled,runtime=runtime,policy=policy,responses=current,head_route=head_route))
            responses += current
            write(output/'phases.json',phases)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=10)
    assert len(phases)==2 and len(responses)==10
    compared = []
    fields = ('case','cap','temperature','top_p','seed','prompt_tokens',
        'output_token_ids','generated_tokens','finish_reason')
    for native,candidate in zip(phases[0]['responses'],phases[1]['responses'],strict=True):
        equal = {key:native[key]==candidate[key] for key in fields}
        compared.append(dict(case=native['case'],equal=equal,passed=all(equal.values()),
            cached_tokens_equal=native['cached_tokens']==candidate['cached_tokens']))
    comparison = dict(passed=all(r['passed'] for r in compared),cases=compared)
    write(output/'comparison.json',comparison)
    source = Path(__file__).parent
    retained = active_view(output/'step_work',output/'active_step_work',
        sha(source/'inference_adk_qat_mtp_scheduler.py'),sha(source/'inference_adk_qat_spec_scheduler.py'),
        draft_tokens=2)
    ledger = coefficients(json.loads((model/'config.json').read_text()))
    accounting = reconcile(output/'active_step_work',responses,ledger)
    assert accounting['completed_requests']==10
    result = dict(passed=comparison['passed'],GPU_UUID=visible,
        checkpoint_sha256=CHECKPOINT_SHA,config_sha256=CONFIG_SHA,
        requests_sha256=settings['requests_sha256'],assistant_revision=settings['assistant_revision'],
        native_runner='V2',async_scheduling=True,draft_tokens=2,max_num_seqs=12,enforce_eager=True,
        phases=phases,comparison=comparison,responses=responses,
        committed_positions_qualified=True,reconciliation=accounting,retained_ledger=retained,
        request_id_randomization_source_sha256=INPUT_PROCESSOR_SHA,
        helper_sha256=HELPER_SHA,task_accuracy_qualified=False,useful_MFU_qualified=False,
        head_dtype_override={'head_dtype':'float32','text_config':{'head_dtype':'float32'}},head_operation_git_commit=admission['Git']['commit'],
        full_quality_qualified=False,
        scope='Native target-only FP32-output head through the dictionary hf_override; BF16 body/weights/draft. '
            'Actual target forward dtype/input/storage and separate draft/config scope are observed per phase. '
            'This does not establish productionB128 or graph head numerical qualification. '
            'Two sequential five-call phases in one native MTP2/QAT/BF16/V2/uni/async/eager engine on '
            'the original actor input. Reset prefix cache and preserve original128/1/2/17 greedy caps '
            'and cached temperature0.2/top-p0.95/seed42 cap128. Only the qualified M32 policy toggles. '
            'Require actual selected M32 calls, native proposal/standard verification and original target '
            'sharing; compare every emitted ID and stop metadata, and independently reconcile actual cache '
            'hits and target FLOPs for all10 responses. Cache-hit equality is descriptive because native '
            'cache/scheduling histories may differ; no fixed-work timing claim. Failures and partial '
            'results remain retained. No full DP6/graphs, '
            'ADK throughput, energy/bandwidth, task-quality, causal speedup or sustained MFU qualification.')
    write(output/'results.json',result)
    if not result['passed']:
        raise ValueError('Paired native MTP2/M32 output/stop comparison failed; preserve both phases')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--spec',type=Path)
    parser.add_argument('--capture',type=Path)
    parser.add_argument('--reference',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.worker:
        worker(args.capture,args.reference,args.output)
    else:
        run(json.loads(args.spec.read_text()),args.output,projection=True,worker_script=Path(__file__).name)


if __name__ == '__main__':
    main()
