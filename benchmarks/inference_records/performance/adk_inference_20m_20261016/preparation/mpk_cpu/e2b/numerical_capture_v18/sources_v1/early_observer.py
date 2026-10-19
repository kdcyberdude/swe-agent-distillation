"""Install real observer-copy graph nodes before native compile/CUDA warmup.

Import is CPU-only. install/arm/take are admitted worker operations. Original
arithmetic and module return objects are untouched; observation graph/caches are
private and require original native335 identity qualification.
"""
from compiled_buffers import capture_last_row

def install(worker):
    import torch
    model=worker.get_model();modules=dict(model.named_modules());rows={};handles=[]
    if hasattr(worker,'_mpk_early_rows'):raise ValueError('early observer already installed')
    device=next(model.parameters()).device
    epoch=torch.zeros((1,),dtype=torch.int64,device=device)
    position=torch.full((1,),-1,dtype=torch.int64,device=device)
    def record(name,kind,module,shapes):
        weight=next(model.parameters());device=weight.device
        row={'module':name,'kind':kind,'dispatch':getattr(getattr(module,'_forward_method',module.forward),'__qualname__',None)}
        for key,shape in shapes.items():row[key]=torch.empty(shape,dtype=torch.int64 if key=='positions' else torch.bfloat16,device=device)
        row['_counts']={key:torch.zeros((1,),dtype=torch.int64,device=device) for key in shapes}
        row['_calls']=torch.zeros((1,),dtype=torch.int64,device=device)
        row['_epoch_seen']=torch.zeros_like(epoch);row['_position_seen']=torch.full_like(position,-1)
        rows[name]=row;return row
    def complete(row):
        row['_calls'].add_(1);row['_epoch_seen'].copy_(epoch);row['_position_seen'].copy_(position)
    def copy(row,key,value):capture_last_row(value,row[key],row['_counts'][key])
    for layer,n in ((0,12288),(15,24576)):
        prefix=f'language_model.model.layers.{layer}';norm=modules[prefix+'.pre_feedforward_layernorm'];mlp=modules[prefix+'.mlp']
        if mlp.gate_up_proj is modules.get(prefix+'.mlp.down_proj'):raise ValueError('unique projections required')
        normrow=record(prefix+'.pre_feedforward_layernorm','norm',norm,{'x':(1,1536),'native':(1,1536)})
        normrow['weight']=norm.weight
        def norm_pre(mod,args,row=normrow):copy(row,'x',args[0])
        def norm_post(mod,args,out,row=normrow):
            copy(row,'native',out[0] if isinstance(out,tuple) else out);complete(row)
        handles.extend([norm.register_forward_pre_hook(norm_pre),norm.register_forward_hook(norm_post)])
        linear=record(prefix+'.mlp.gate_up_proj','linear',mlp.gate_up_proj,{'x':(1,1536),'native':(1,n)})
        linear['weight']=mlp.gate_up_proj.weight;linear['quant_method']=type(mlp.gate_up_proj.quant_method).__qualname__
        if linear['quant_method']!='UnquantizedLinearMethod':raise ValueError('original E2B projection required')
        gelu=record(prefix+'.mlp.act_fn','gelu_mul',mlp.act_fn,{'x':(1,n),'native':(1,n//2)})
        if gelu['dispatch'] not in ('GeluAndMul.forward_native','GeluAndMul.forward_cuda'):raise ValueError('unknown GELU dispatch')
        gelu['capture_contract']='unique gate_up_proj output -> down_proj input'
        def gate_pre(mod,args,row=linear):copy(row,'x',args[0])
        def gate_post(mod,args,out,l=linear,g=gelu):
            value=out[0] if isinstance(out,tuple) else out
            copy(l,'native',value);copy(g,'x',value);complete(l)
        def down_pre(mod,args,row=gelu):copy(row,'native',args[0]);complete(row)
        handles.extend([mlp.gate_up_proj.register_forward_pre_hook(gate_pre),mlp.gate_up_proj.register_forward_hook(gate_post),mlp.down_proj.register_forward_pre_hook(down_pre)])
    for layer,d in ((0,256),(4,512)):
        prefix=f'language_model.model.layers.{layer}.self_attn';attn=modules[prefix]
        row=record(prefix+'.rotary_emb','rope',attn.rotary_emb,{'positions':(1,),'q':(1,8*d),'k':(1,d),'q_out':(1,8*d),'k_out':(1,d)})
        row['cos_sin']=attn.rotary_emb.cos_sin_cache
        row['capture_contract']='unique attention positions / q_norm,k_norm outputs -> unique attn inputs'
        def attention_pre(mod,args,kwargs,r=row,is_first=(layer==0)):
            # Gemma4DecoderLayer calls self_attn with keyword positions/hidden_states.
            actual_positions=args[0] if args else kwargs['positions']
            if is_first:position.copy_(actual_positions[-1:])
            copy(r,'positions',actual_positions)
        def q_post(mod,args,out,r=row):copy(r,'q',out.flatten(-2,-1))
        def k_post(mod,args,out,r=row):copy(r,'k',out.flatten(-2,-1))
        def attn_pre(mod,args,r=row):
            copy(r,'q_out',args[0]);copy(r,'k_out',args[1]);complete(r)
        handles.extend([attn.register_forward_pre_hook(attention_pre,with_kwargs=True),attn.q_norm.register_forward_hook(q_post),attn.k_norm.register_forward_hook(k_post),attn.attn.register_forward_pre_hook(attn_pre)])
    worker._mpk_early_epoch=epoch;worker._mpk_early_position=position
    worker._mpk_early_rows=rows;worker._mpk_early_handles=handles;worker._mpk_early_armed=False


def arm(worker):
    import torch
    if not hasattr(worker,'_mpk_early_rows'):raise ValueError('observer must be installed before native compile/warmup')
    if worker._mpk_early_armed:raise ValueError('observer already armed')
    torch.cuda.current_stream().synchronize()
    worker._mpk_early_epoch.add_(1)
    for row in worker._mpk_early_rows.values():
        row['_epoch_seen'].zero_();row['_position_seen'].fill_(-1)
        row['_calls'].zero_()
        for count in row['_counts'].values():count.zero_()
    worker._mpk_early_armed=True
    return {'armed':True,'expected_records':8,'scope':'precompiled copy graph, final actual B1 native invocation required'}


def take(worker,expected_position,expected_invocations):
    import torch
    if not getattr(worker,'_mpk_early_armed',False):raise ValueError('observer not armed')
    if type(expected_position)is not int or not 0<=expected_position<32768 or type(expected_invocations)is not int or expected_invocations<1:raise ValueError('actual completed native position/invocation contract required')
    torch.cuda.current_stream().synchronize();result={};calls=[]
    epoch=int(worker._mpk_early_epoch.item())
    for name,row in worker._mpk_early_rows.items():
        count=int(row['_calls'].item());calls.append(count)
        if count!=expected_invocations or int(row['_epoch_seen'].item())!=epoch or epoch<1 or int(row['_position_seen'].item())!=expected_position:raise ValueError('native runtime epoch/position/invocation tag mismatch')
        if count<1 or any(int(v.item())!=1 for v in row['_counts'].values()):raise ValueError('no completed genuine B1 observer replay')
        copied={key:(value.detach().clone() if key in row['_counts'] else value) for key,value in row.items() if not key.startswith('_')}
        copied['completed_native_invocations']=count;copied['actual_epoch']=epoch;copied['actual_position']=expected_position
        event=torch.cuda.Event();event.record(torch.cuda.current_stream());copied['producer_event']=event
        result[name]=copied
    if len(result)!=8 or len(set(calls))!=1:raise ValueError('per-layer compiled invocation counts differ')
    # Host checks below use completed real clones, never tracing-time tensors.
    for layer in (0,15):
        prefix=f'language_model.model.layers.{layer}'
        norm=result[prefix+'.pre_feedforward_layernorm'];linear=result[prefix+'.mlp.gate_up_proj'];gelu=result[prefix+'.mlp.act_fn']
        if not torch.equal(norm['native'],linear['x']) or not torch.equal(linear['native'],gelu['x']):raise ValueError('actual same-invocation native chain differs')
    positions=[int(result[f'language_model.model.layers.{layer}.self_attn.rotary_emb']['positions'].item()) for layer in (0,4)]
    if positions!=[expected_position,expected_position]:raise ValueError('actual native RoPE positions differ from completed native position')
    worker._mpk_early_armed=False
    return result
