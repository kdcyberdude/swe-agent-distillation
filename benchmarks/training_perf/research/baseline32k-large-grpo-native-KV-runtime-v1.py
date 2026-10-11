"""Observe already-written native layer0 KV; compiled model outputs stay unchanged."""
from pathlib import Path
from types import FunctionType,MethodType
origin=__import__('baseline32k-large-grpo-native-body-replay-runtime-v5')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior=__import__('baseline32k-large-grpo-native-body-replay-runtime-v5')
FIXTURE=HERE/'baseline32k-large-grpo-native-KV-input-v1.json'
PREP=HERE/'baseline32k-large-grpo-native-KV-PREP-v1.json'
AP=HERE/'baseline32k-large-grpo-native-KV-admitted-v1.json'
CONTROL=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-retained-first-token-native-body-replay-v5'
def operation():
    return dict(prior.operation(),kind='large_QAT_native_existing_layer0_KV_correspondence_v1',
        native_compiled_auxiliary_outputs=False,compiled_model_return_changed=False,
        native_KV_layer_index=0,native_KV_prediction_position=1609,
        native_KV_expected_dtype='bfloat16',native_KV_layout='blocks,KVheads,blocktokens,concatenated_KV_head_dim',
        native_KV_scale_or_RoPE_changed=False,native_compilation_cache_scope='Original earned BODY5 cache/environment unchanged.',
        native_control_q=-.20557022094726562,native_control_q_max_abs=1e-4,
        native_control_final_hidden_sha256='b074162c00f0568b268bbc471950ac67f706e57e11343fcf21c88fef95c61fbb',
        expected_target_initial_cache_hits=1216,learner_full_row_tokens=1646,
        attribution_requires_q_sampler_hidden_cache_calibration=True)
check_fixture=FunctionType(prior.check_fixture.__code__,globals(),'check_fixture',prior.check_fixture.__defaults__)
body_install=FunctionType(prior.install.__code__,globals(),'body_install',prior.install.__defaults__)
body_uninstall=FunctionType(prior.uninstall.__code__,globals(),'body_uninstall',prior.uninstall.__defaults__)
original_run=FunctionType(prior.original_run.__code__,globals(),'original_run',prior.original_run.__defaults__)
host_run=FunctionType(prior.run_native.__code__,globals(),'host_run',prior.run_native.__defaults__)
terminal=prior.terminal

def retain_KV(torch,runner,state,config):
    batch=state.input_batch
    if batch.num_reqs!=1 or batch.positions[batch.logits_indices].cpu().tolist()!=[1609]:return
    attention=runner.model.language_model.model.layers[0].self_attn.attn
    cache=attention.kv_cache;metadata=state.attn_metadata[attention.layer_name]
    require(attention.attn_backend.get_name()=='TRITON_ATTN'
        and attention.kv_sharing_target_layer_name is None and attention.kv_cache_dtype=='auto'
        and cache.dtype==torch.bfloat16 and cache.ndim==4
        and cache.shape[1]==16 and cache.shape[3]==512 and metadata.use_cascade is False,
        'Actual unquantized layer0 native16KV/256dim logical Triton cache')
    row=int(batch.logits_indices[0].item())
    slot=int(state.slot_mappings_by_layer[attention.layer_name][row].item())
    block_tokens=cache.shape[2];block,offset=divmod(slot,block_tokens)
    require(slot>=0 and block<cache.shape[0] and block_tokens==16
        and int(metadata.slot_mapping[row].item())==slot
        and int(metadata.block_table[0,1609//block_tokens].item())==block,
        'Actual current-query slot and request block table agree; no inferred cache location')
    selected=cache[block,:,offset,:];raw=bytes_of(torch,selected)
    require(len(raw)==16384,'Only actual one-token K/V cache row copied')
    write(Path(config['output'])/'native-layer0-KV-witness.json',dict(checked_at_UTC=utc(),
        worker_PID=os.getpid(),request_id=batch.req_ids[0],represented_prefix_sha256=config['fixture']['prompt_sha256'],
        prediction_position=1609,action_position=1610,token_id=100,layer_name=attention.layer_name,
        cache_layout='B,H,N,2*head_dim',cache_dtype='bfloat16',cache_shape=list(cache.shape),cache_stride=list(cache.stride()),
        cache_storage_offset=cache.storage_offset(),actual_slot=slot,actual_block=block,actual_block_token_offset=offset,
        current_query_row=row,head_dim=256,KV_heads=16,selected_shape=[16,512],BF16_KV_hex=raw.hex(),
        BF16_KV_sha256=hashlib.sha256(raw).hexdigest(),K_includes_native_k_norm_and_RoPE=True,
        V_includes_native_weightless_v_norm=True,KV_quantization_scheme=None,
        K_scale=float(attention._k_scale.item()),V_scale=float(attention._v_scale.item()),
        compiled_outputs_or_attention_function_changed=False,cache_mutated_by_observer=False,
        final_chunk_computed_tokens=int(batch.num_computed_tokens_np[0]),
        final_chunk_scheduled_tokens=int(batch.num_scheduled_tokens[0]),
        learner_full1646_M_vs_native_cached394_M_distinction=True,
        backward_steps=0,optimizer_steps=0,new_rollouts=0,MFU=None))

def install(worker,config):
    import torch
    result=body_install(worker,config);runner=worker.model_runner
    original_tokens=runner.sample_tokens
    try:
        require(runner.use_aux_hidden_state_outputs is False
            and not runner.model.language_model.model.aux_hidden_state_layers
            and runner.speculative_config is None,'Exact original nonspeculative BODY5 compiled output')
        runner._KV_original_tokens=original_tokens
        def observed_tokens(self,*args,**kwargs):
            with torch.inference_mode():
                state=self.execute_model_state
                if state is not None:retain_KV(torch,self,state,config)
            return original_tokens(*args,**kwargs)
        runner.sample_tokens=MethodType(observed_tokens,runner)
    except BaseException:
        runner.sample_tokens=original_tokens
        if hasattr(runner,'_KV_original_tokens'):del runner._KV_original_tokens
        body_uninstall(worker);raise
    return dict(result,native_KV_observer=True,compiled_model_outputs_changed=False)
def uninstall(worker):
    runner=worker.model_runner;runner.sample_tokens=runner._KV_original_tokens
    del runner._KV_original_tokens
    return dict(body_uninstall(worker),original_sample_tokens_restored=True)
def run_native(output,fixture,factory=None,sampling_factory=None):
    result=host_run(output,fixture,factory,sampling_factory)
    witness=read(Path(output)/'native-body-witness.json');KV=read(Path(output)/'native-layer0-KV-witness.json')
    hits=read(Path(output)/'target-prefix-cache.json')['actual_num_cached_tokens']
    error=abs(witness['native_q']-operation()['native_control_q'])
    calibration=dict(checked_at_UTC=utc(),native_control_q_abs_error=error,
        native_control_q_reproduced=math.isfinite(error) and error<=1e-4,
        actual_initial_cache_hits=hits,actual_initial_cache_hits_match_control=hits==1216,
        native_final_hidden_matches_control=witness['BF16_hidden_sha256']==operation()['native_control_final_hidden_sha256'],
        native_postsoftcap_sampler_matches_control=witness['postsoftcap_sampler_logits_sha256']==fixture['historical_native_postsoftcap_sampler_logits_sha256'],
        native_KV_evidence_sha256=sha(Path(output)/'native-layer0-KV-witness.json'),
        actual_slot_and_block_table_checked=True,learner_full_row_tokens=1646,
        layer_attribution_admitted=False,learner_gradient_qualified=False,training_quality_qualified=False,
        exact_hash_gate_scope='Observer repeatability on retained input, not numerical/training quality.',
        optimizer_steps=0,complete_cycles=0,MFU=None)
    calibration['layer_attribution_admitted']=all(calibration[key] for key in ('native_control_q_reproduced',
        'actual_initial_cache_hits_match_control','native_final_hidden_matches_control','native_postsoftcap_sampler_matches_control'))
    write(Path(output)/'native-KV-calibration.json',calibration)
    require(calibration['layer_attribution_admitted'],'Passive KV observation did not reproduce earned native BODY5 control; attribution held')
    return dict(result,native_KV_observation_calibrated=True)
