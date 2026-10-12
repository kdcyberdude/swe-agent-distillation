"""Same earned native math, two actual fresh past rows across60 attention stages."""
from types import FunctionType
stage_prior=__import__('baseline32k-large-grpo-depth-window-native-runtime-v1')
globals().update({name:value for name,value in vars(stage_prior).items() if not name.startswith('__')})
observer=__import__('baseline32k-large-grpo-past-row-window20-observer-v1')
FIXTURE=HERE/'baseline32k-large-grpo-past-row-window20-native-input-v1.json'
PREP=HERE/'baseline32k-large-grpo-past-row-window20-native-PREP-v1.json'
AP=HERE/'baseline32k-large-grpo-past-row-window20-native-admitted-v1.json'
WINDOW_CONTROL=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-native-depth-window-v1'
def operation():
    return dict(stage_prior.operation(),past_stage_positions=[1430,1431],past_stage_layers=list(range(60)),
        past_stage_fields=['Q','KV_current','O'],past_stage_extra_tensor_bytes=6389760,
        actual_scheduled_input_token_and_absolute_position_required=True,
        fresh_past_slot_blocktable_liveKV_agreement_required=True,
        local20_past1431_attended_positions=[408,1432],local20_full_KV_extra_bytes=16777216)
for name,value in vars(stage_prior).items():
    if isinstance(value,FunctionType) and value.__globals__ is vars(stage_prior) and name not in ('operation','run_native'):
        function=FunctionType(value.__code__,globals(),value.__name__,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;globals()[name]=function
# Original window source uses a privately compiled global dictionary.
depth_run_native=FunctionType(stage_prior.depth_run_native.__code__,globals(),'depth_run_native')
window_run_native=FunctionType(stage_prior.run_native.__code__,globals(),'window_run_native')
original_retain_KV=stage_prior.retain_KV
def token_identity(positions,tokens,fixture,computed,scheduled):
    require(computed==1216 and scheduled==394 and positions==[1430,1431]
        and tokens==[fixture['prompt_token_ids'][position] for position in positions],
        'Actual model InputBatch token IDs and absolute positions at fresh214/215, computed1216/scheduled394')
    return dict(actual_absolute_positions=positions,actual_model_input_token_ids=tokens,
        expected_input_token_ids=[fixture['prompt_token_ids'][position] for position in positions],
        actual_query_rows=[214,215],actual_computed_tokens=computed,actual_scheduled_tokens=scheduled,
        actual_model_input_identity_checked=True)
def retain_KV(torch,runner,state,config):
    original_retain_KV(torch,runner,state,config)
    batch=state.input_batch
    if batch.num_reqs!=1 or batch.positions[batch.logits_indices].cpu().tolist()!=[1609]:return
    indices=[214,215]
    evidence=token_identity(batch.positions[indices].cpu().tolist(),batch.input_ids[indices].cpu().tolist(),
        config['fixture'],int(batch.num_computed_tokens_np[0]),int(batch.num_scheduled_tokens[0]))
    write(Path(config['output'])/'native-past-row-token-identity.json',dict(evidence,
        request_id=batch.req_ids[0],represented_prefix_sha256=config['fixture']['prompt_sha256'],
        actual_model_input_batch_source='vllm.v1.worker.gpu.input_batch.InputBatch.input_ids/positions',
        observed_after_original_forward_before_original_sampler=True,math_changed=False))
def check_past_rows(closure,fixture):
    require([row['index'] for row in closure['rows']]==list(range(60)),'Actual complete60 layer ordering')
    for row in closure['rows']:
        require([item['position'] for item in row['past_rows']]==[1430,1431],'Exactly original fresh past rows')
        for item in row['past_rows']:
            shape=observer.geometry(row['index']);position=item['position']
            require(item['expected_token_id']==fixture['prompt_token_ids'][position]
                and item['query_row']==position-1216 and item['actual_offset']==position%shape['block_tokens']
                and set(item['fields'])==({'Q','KV_current','O','KV_attended'} if row['index']==20 and position==1431 else {'Q','KV_current','O'}),'Live token/position/cache correspondence and complete original stage')
            require(item['fields']['Q']['shape']==item['fields']['O']['shape']==[32,shape['D']]
                and item['fields']['KV_current']['shape']==[shape['KV'],2*shape['D']],
                'Defined mathematical head widths only; no physical padding')
def run_native(output,fixture,factory=None,sampling_factory=None):
    result=window_run_native(output,fixture,factory,sampling_factory)
    closure=read(Path(output)/'native-depth-sweep.json');check_past_rows(closure,fixture)
    identity=read(Path(output)/'native-past-row-token-identity.json')
    require(identity['actual_model_input_identity_checked'],'Actual input tokens and absolute positions checked after forward')
    reference=read(WINDOW_CONTROL/'worker/native-depth-sweep.json')
    require(all(row['fields'][field]['sha256']==old['fields'][field]['sha256']
        for row,old in zip(closure['rows'],reference['rows']) for field in row['fields']),
        'Every previous current/global/window field reproduces before past-row attribution')
    write(Path(output)/'native-past-row-stage-calibration.json',dict(checked_at_UTC=utc(),
        actual_model_input_identity=identity,all60_original_current_and_windows_reproduced=True,
        all60_past_rows_complete=True,positions=[1430,1431],original_q_sampler_hidden_cache_controls_unchanged=True,
        native_window_calibration_sha256=sha(Path(output)/'native-depth-window-calibration.json'),
        original_math_changed=False,backward_steps=0,optimizer_steps=0,new_rollouts=0,
        MFU=None,numerical_qualified=False,training_quality_qualified=False))
    control=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-native-past-row-stage-v1/worker/native-depth-sweep.json'
    previous=read(control)
    require(all(item['fields'][field]['sha256']==old['fields'][field]['sha256']
        for row,before in zip(closure['rows'],previous['rows']) for item,old in zip(row['past_rows'],before['past_rows'])
        for field in ('Q','KV_current','O')),'Every earned60×2 past Q/KV/O control reproduces')
    target=closure['rows'][20]['past_rows'][1];field=target['fields']['KV_attended'];layout=target['attended_layout']
    require(field['shape']==[16,1024,512] and field['bytes']==16777216
        and layout['logical_positions']==[408,1432] and layout['logical_pages']==list(range(25,90))
        and layout['attended_positions']==1024 and layout['masked_future_or_physical_padding_values_copied']==0,
        'Exactly65 actualpages/1024 defined local20 keys for1431; no future/undefined tail')
    write(Path(output)/'native-window20-calibration.json',dict(checked_at_UTC=utc(),
        every_earned_all60_past_row_control_reproduced=True,past_control=str(control),past_control_sha256=sha(control),
        layer=20,position=1431,complete_defined_attended_window=True,positions=[408,1432],
        original_math_changed=False,optimizer_steps=0,numerical_qualified=False,training_quality_qualified=False))
    return dict(result,actual_two_past_rows_all60_complete=True,local20_past1431_window_complete=True)
