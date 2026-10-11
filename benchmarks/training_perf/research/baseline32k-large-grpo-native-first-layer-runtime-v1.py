"""Observe native embedding/layer0 boundaries on the reproduced warm fixed prefix."""
from pathlib import Path
from types import FunctionType,MethodType
origin = __import__('baseline32k-large-grpo-native-body-replay-runtime-v5')
globals().update({name:value for name,value in vars(origin).items() if not name.startswith('__')})
prior = origin
FIXTURE = HERE/'baseline32k-large-grpo-native-first-layer-input-v1.json'
PREP = HERE/'baseline32k-large-grpo-native-first-layer-PREP-v1.json'
AP = HERE/'baseline32k-large-grpo-native-first-layer-admitted-v1.json'
CONTROL = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-retained-first-token-native-body-replay-v5'

def operation():
    return dict(prior.operation(),kind='large_QAT_native_embedding_layer0_correspondence_diagnostic_v1',
        native_auxiliary_boundaries=[0,1],expected_target_native_cache_hits=1216,
        native_control_q=-0.20557022094726562,native_control_reproduction_max_abs=1e-4,
        native_control_final_hidden_sha256='b074162c00f0568b268bbc471950ac67f706e57e11343fcf21c88fef95c61fbb',
        require_native_control_postsoftcap_row_identity=True,learner_input_tokens_required=1646,
        original_q_gate_qualification=False,layer_attribution_requires_observation_calibration=True)

for name in ('check_fixture',):
    function = getattr(prior,name)
    globals()[name] = FunctionType(function.__code__,globals(),name,function.__defaults__)
body_install = FunctionType(prior.install.__code__,globals(),'body_install',prior.install.__defaults__)
body_uninstall = FunctionType(prior.uninstall.__code__,globals(),'body_uninstall',prior.uninstall.__defaults__)
original_run = FunctionType(prior.original_run.__code__,globals(),'original_run',prior.original_run.__defaults__)
host_run = FunctionType(prior.run_native.__code__,globals(),'host_run',prior.run_native.__defaults__)
terminal = prior.terminal

def install(worker,config):
    import torch
    result = body_install(worker,config)
    runner = worker.model_runner
    language = runner.model.language_model
    model = language.model
    original_tokens = runner.sample_tokens
    original_layers = model.aux_hidden_state_layers
    original_flag = runner.use_aux_hidden_state_outputs
    try:
        require(not original_layers and original_flag is False and runner.speculative_config is None
            and not model.fast_prefill_enabled,'Only original nonspeculative ordinary dense native path')
        runner.model.set_aux_hidden_state_layers((0,1))
        runner.use_aux_hidden_state_outputs = True
        runner._first_layer_original_tokens = original_tokens
        runner._first_layer_original_aux = (original_layers,original_flag)
        def observed_tokens(self,*args,**kwargs):
            with torch.inference_mode():
                state = self.execute_model_state
                if state is not None:
                    batch = state.input_batch
                    if batch.num_reqs == 1 and batch.positions[batch.logits_indices].cpu().tolist() == [1609]:
                        require(batch.num_draft_tokens == 0 and len(state.aux_hidden_states) == 2
                            and tuple(model.aux_hidden_state_layers) == (0,1), 'Actual two native auxiliary boundaries')
                        rows = []
                        for boundary,value in zip((0,1),state.aux_hidden_states):
                            row = value[batch.logits_indices]
                            require(tuple(row.shape) == (1,5376) and row.dtype == torch.bfloat16,
                                'Actual finalquery BF16 auxiliary row geometry')
                            raw = bytes_of(torch,row)
                            rows.append(dict(boundary=boundary,shape=[1,5376],BF16_hex=raw.hex(),
                                sha256=hashlib.sha256(raw).hexdigest()))
                        write(Path(config['output'])/'native-first-layer-witness.json',dict(checked_at_UTC=utc(),
                            worker_PID=os.getpid(),represented_prefix_sha256=config['fixture']['prompt_sha256'],
                            prediction_position=1609,action_position=1610,token_id=100,
                            final_chunk_computed_tokens=int(batch.num_computed_tokens_np[0]),
                            final_chunk_scheduled_tokens=int(batch.num_scheduled_tokens[0]),boundaries=rows,
                            compiled_auxiliary_output_is_not_assumed_historical=True,original_math_changed=False,
                            backward_steps=0,optimizer_steps=0,new_rollouts=0,MFU=None))
            return original_tokens(*args,**kwargs)
        runner.sample_tokens = MethodType(observed_tokens,runner)
    except BaseException:
        runner.model.set_aux_hidden_state_layers(tuple(original_layers))
        runner.use_aux_hidden_state_outputs = original_flag
        for name in ('_first_layer_original_tokens','_first_layer_original_aux'):
            if hasattr(runner,name):delattr(runner,name)
        body_uninstall(worker)
        raise
    return dict(result,native_auxiliary_boundaries=[0,1])

def uninstall(worker):
    runner = worker.model_runner
    runner.sample_tokens = runner._first_layer_original_tokens
    layers,flag = runner._first_layer_original_aux
    runner.model.set_aux_hidden_state_layers(tuple(layers));runner.use_aux_hidden_state_outputs=flag
    del runner._first_layer_original_tokens,runner._first_layer_original_aux
    return dict(body_uninstall(worker),restored_auxiliary_output_configuration=True)

def run_native(output,fixture,factory=None,sampling_factory=None):
    result = host_run(output,fixture,factory,sampling_factory)
    witness = read(Path(output)/'native-body-witness.json')
    hits = read(Path(output)/'target-prefix-cache.json')['actual_num_cached_tokens']
    aux = read(Path(output)/'native-first-layer-witness.json')
    q_delta = abs(witness['native_q']-operation()['native_control_q'])
    calibration = dict(checked_at_UTC=utc(),native_control_q_abs_error=q_delta,
        native_control_q_reproduced=math.isfinite(q_delta) and q_delta <= 1e-4,
        actual_target_cache_hits=hits,actual_target_cache_hits_match_control=hits == 1216,
        native_final_hidden_matches_control=witness['BF16_hidden_sha256'] == operation()['native_control_final_hidden_sha256'],
        native_postsoftcap_row_matches_control=witness['postsoftcap_sampler_logits_sha256'] == fixture['historical_native_postsoftcap_sampler_logits_sha256'],
        exact_hash_gate_scope='Observer repeatability on this retained input, not numerical/training quality qualification.',
        auxiliary_boundaries=[x['boundary'] for x in aux['boundaries']],layer_attribution_admitted=False,
        learner_gradient_qualified=False,training_quality_qualified=False,optimizer_steps=0,complete_cycles=0,MFU=None)
    calibration['layer_attribution_admitted'] = all(calibration[x] for x in ('native_control_q_reproduced',
        'actual_target_cache_hits_match_control','native_final_hidden_matches_control','native_postsoftcap_row_matches_control'))
    write(Path(output)/'native-first-layer-calibration.json',calibration)
    require(calibration['layer_attribution_admitted'],'Retained observation calibration failed; auxiliary witnesses remain diagnostic only')
    return dict(result,native_first_layer_observation_calibrated=True)
