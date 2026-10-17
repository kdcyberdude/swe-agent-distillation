"""Real registered MPK resident greedy generation, pending compile/GPU admission.

No imports of GPU libraries on module import. Inputs must already bind original
native BF16 model/contiguous KV via the proven native-prefill adapter. No weight
loader, substitute graph, default executor or host per-token loop exists here.
"""
def decode(runtime,bridge,epoch,token,position,logits,config,first_token,prompt_length,max_tokens,stream,output_dir):
    import torch
    import mirage
    from decode_graph_v3 import graph
    from lowerer import E2BLowerer
    from onepass import OutputRuntime
    if runtime._is_compiled or runtime.mode!='onepass' or runtime.profiler_tensor is not None:
        raise ValueError('fresh real ONEPASS runtime without legacy per-task profiler required')
    if config['text_config']['num_hidden_layers']!=35 or config['text_config']['vocab_size']!=262144:
        raise ValueError('original E2B35-layer vocabulary required')
    if type(first_token)is not int or not 0<=first_token<262144 or not 1<=prompt_length<32768 or not 1<=max_tokens<=512:
        raise ValueError('original native prefill token and bounded32K/512 policy required')
    cap=min(max_tokens,32768-prompt_length)
    from boundary import bind,validate_before_launch
    if first_token!=bridge.generated[0] or prompt_length!=len(bridge.prompt) or min(max_tokens,32768-prompt_length)!=bridge.max_new_tokens:
        raise ValueError('native request policy changed')
    symbols,logits_symbol,actual=bind(runtime,bridge,epoch,token,position,logits,stream)
    if token.device!=position.device or token.device.type!='cuda' or token.dtype!=torch.int64 or position.dtype!=torch.int64 or token.shape!=(1,) or position.shape!=(1,):
        raise ValueError('actual current token/position bindings required')
    with torch.cuda.stream(stream):
        if int(token.item())!=first_token or int(position.item())!=prompt_length:
            raise ValueError('native prefill boundary changed')
        controls={
            'resident_next_token':torch.full((1,),-1,dtype=torch.int64,device=token.device),
            'resident_state':torch.tensor([1,prompt_length,cap,0,first_token,0,0,0],dtype=torch.int64,device=token.device),
            'resident_output_tokens':torch.full((512,),-1,dtype=torch.int64,device=token.device),
            'resident_iteration_trace':torch.full((512,4),-1,dtype=torch.int64,device=token.device),
        }
        controls['resident_output_tokens'][0]=first_token
        attached={name:runtime.attach_input(tensor,name) for name,tensor in controls.items()}
        lowered=E2BLowerer(OutputRuntime(runtime,logits_symbol),symbols,
            mirage.bfloat16, mirage.float32,
            runtime.gemma4_kv_store_layer,runtime.gemma4_attention_layer).build(graph(config))
        maxima=runtime.new_tensor((1,256),dtype=mirage.float32,name='resident_partial_maxima')
        indices=runtime.new_tensor((1,256),dtype=mirage.int64,name='resident_partial_indices')
        runtime.gemma4_greedy_layer(lowered['logits'],maxima,indices,attached['resident_next_token'])
        runtime.compile(output_dir=str(output_dir),resident_greedy=True)
        # Exactly ONE host launch. END→BEGIN, token/KV positions and stopping
        # advance entirely on device until natural EOS or the unchanged cap.
        validate_before_launch(runtime,bridge,epoch,stream,actual,controls)
        bridge.state='awaiting_accept'
        try:
            runtime(default_stream=stream)
        except BaseException:
            bridge.cancel()
            raise
        stream.synchronize()
        state=controls['resident_state'].cpu().tolist()
        outputs=controls['resident_output_tokens'].cpu().tolist()
        trace=controls['resident_iteration_trace'].cpu().tolist()
    count=state[0]
    if not 1<=count<=cap or state[3] not in (1,2) or state[5]!=count-1:
        raise ValueError('resident state did not complete coherently')
    tokens=outputs[:count]
    if tokens[0]!=first_token or any(not 0<=token<262144 for token in tokens):raise ValueError('invalid resident generated tokens')
    eos=tokens[-1] in (1,106,50)
    if (state[3]==1)!=eos or (state[3]==2 and count!=cap):raise ValueError('natural EOS/cap state differs')
    used=trace[:count]
    if any(row[1:]!=[i,prompt_length+i,tokens[i]] or row[0]<0 for i,row in enumerate(used)):
        raise ValueError('device END iteration trace differs from generated state')
    if any(a[0]>b[0] for a,b in zip(used,used[1:])):raise ValueError('device64-bit END trace is not monotonic')
    bridge._require_live()
    if bridge.epoch!=epoch:raise ValueError('native epoch changed during resident execution')
    bridge.generated=tuple(tokens);bridge.state='finished'
    return {'token_ids':tokens,'finish_reason':'stop' if eos else 'length',
            'stop_reason':tokens[-1] if eos and tokens[-1]!=1 else None,
            'completed_model_steps':state[5],'device_END_trace':used,'host_model_launches':1,
            'scope':'native prefill + B1 resident greedy model decoding; sampled RNG/cancellation/full serving integration unimplemented',
            'qualified':False},controls
