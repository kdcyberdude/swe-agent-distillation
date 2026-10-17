"""Admitted-runtime driver skeleton using actual native LLM/RPC APIs.

No default/fake runtime exists: coordinator supplies a sealed factory that uses
real adapter.bind_runtime/attach_input, the graph lowerer, and compiled ONEPASS.
This file never creates LLM or runs inference on import.
"""
import json
from pathlib import Path
from cache_binding import stop_policy,generate_greedy


def _run(llm,public_request,state_path,generation_config_path,max_tokens,runtime_factory,output):
    from vllm import SamplingParams
    prompt=public_request['prompt_token_ids']
    generation=json.loads(Path(generation_config_path).read_text())
    policy=stop_policy(generation,max_tokens,len(prompt))
    # Actual InputProcessor applies generation_config_fields through this exact
    # method. ModelConfig.get_diff_sampling_param intentionally EXCLUDES EOS.
    processor=llm.llm_engine.input_processor
    effective=SamplingParams(temperature=0.,max_tokens=max_tokens,seed=None,logprobs=None)
    effective.update_from_generation_config(processor.generation_config_fields,processor.renderer.get_eos_token_id())
    if effective.all_stop_token_ids!=policy['eos_ids'] or effective.eos_token_id!=policy['primary_eos_id'] or effective.ignore_eos:
        raise ValueError('effective native generation EOS policy differs')
    if not callable(runtime_factory):raise NotImplementedError('sealed actual MPK factory required')
    arm=llm.collective_rpc('e2b_export_arm',args=(prompt,str(state_path)))
    (Path(output)/'native_arm.json').write_text(json.dumps(arm,indent=2)+'\n')
    if len(arm)!=1 or not arm[0]['armed']:raise ValueError('single actual MP0 native worker required')
    try:
        # Same original greedy seedNone/noLP. Native produces first token only;
        # candidate total remaining cap includes this token. This development
        # handoff changes native request cap and requires matched output checks.
        replies=llm.generate([{'prompt_token_ids':prompt}],SamplingParams(temperature=0.,max_tokens=1,seed=None,logprobs=None),use_tqdm=False)
        if len(replies)!=1 or list(replies[0].prompt_token_ids)!=prompt or len(replies[0].outputs)!=1:
            raise ValueError('native prefill prompt/response coverage')
        row=replies[0].outputs[0]
        if len(row.token_ids)!=1:raise ValueError('native prefill did not produce one actual token')
        metrics=replies[0].metrics
        if metrics is None or metrics.is_corrupted or metrics.num_preemptions:
            raise ValueError('native prefill corrupted/preempted')
    except BaseException:
        # The worker restores wrappers even on incomplete owner export.
        try:llm.collective_rpc('e2b_export_take')
        except Exception:pass
        raise
    (Path(output)/'native_first_token.json').write_text(json.dumps({'token_id':int(row.token_ids[0]),'finish_reason':row.finish_reason,'stop_reason':row.stop_reason,'qualified':False},indent=2)+'\n')
    exports=llm.collective_rpc('e2b_export_take')
    if len(exports)!=1:raise ValueError('native same-process export coverage')
    export=exports[0]
    step=runtime_factory(export,arm[0]['identity'],int(row.token_ids[0]))
    output=Path(output)
    def retain(tokens):
        (output/'partial.json').write_text(json.dumps({'token_ids':tokens,'qualified':False})+'\n')
    try:
        result=generate_greedy(row.token_ids[0],step,policy,retain)
        result.update(qualified=False,scope='native prefill + persistent model steps + host greedy sampling/token loop; no full persistent serving claim')
        (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        return result
    finally:step.close()


def run(llm,public_request,state_path,generation_config_path,max_tokens,runtime_factory,output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    (output/'public_input.json').write_text(json.dumps({'dataset':public_request['dataset'],
        'index':public_request['index'],'prompt_token_ids':public_request['prompt_token_ids'],
        'max_total_generated_tokens':max_tokens,'native_prefill_generated_tokens':1,
        'scope':'development nativeprefill cap1 plus candidate hostloop; full matched qualification pending'},indent=2)+'\n')
    try:return _run(llm,public_request,state_path,generation_config_path,max_tokens,runtime_factory,output)
    except BaseException as error:
        (output/'failure.json').write_text(json.dumps({'error_type':type(error).__name__,
            'error':str(error),'qualified':False},indent=2)+'\n')
        raise
