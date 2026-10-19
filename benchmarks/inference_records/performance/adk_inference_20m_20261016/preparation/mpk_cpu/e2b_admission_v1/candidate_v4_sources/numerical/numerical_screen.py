"""Actual captured native tensors → registered persistent MPK task chain.

Called only inside an admitted worker with a fresh shared-factory RuntimeBundle.
No constructor, fake weights, fallback kernels or CUDA import on module import.
"""
import hashlib
import json
from pathlib import Path

def validate_metadata(rows,config):
    text=config['text_config']
    if text['hidden_size']!=1536 or text['num_hidden_layers']!=35:raise ValueError('original E2B config required')
    for layer,n in ((0,12288),(15,24576)):
        prefix=f'language_model.model.layers.{layer}'
        norm=rows[prefix+'.pre_feedforward_layernorm'];linear=rows[prefix+'.mlp.gate_up_proj'];gelu=rows[prefix+'.mlp.act_fn']
        expected=[(norm['x'],(1,1536)),(norm['weight'],(1536,)),(norm['native'],(1,1536)),(linear['x'],(1,1536)),(linear['weight'],(n,1536)),(linear['native'],(1,n)),(gelu['x'],(1,n)),(gelu['native'],(1,n//2))]
        for tensor,shape in expected:
            if tuple(tensor.shape)!=shape or str(tensor.dtype)!='torch.bfloat16' or not tensor.is_contiguous():raise ValueError('actual captured BF16 model shape/layout mismatch')
        if linear['quant_method']!='UnquantizedLinearMethod':raise ValueError('no E2B quantization substitution')
        if not norm['dispatch'] or not gelu['dispatch']:raise ValueError('actual selected native dispatch absent')
    for layer,d in ((0,256),(4,512)):
        row=rows[f'language_model.model.layers.{layer}.self_attn.rotary_emb']
        for key,shape in [('q',(1,8*d)),('q_out',(1,8*d)),('k',(1,d)),('k_out',(1,d))]:
            t=row[key]
            if tuple(t.shape)!=shape or str(t.dtype)!='torch.bfloat16' or not t.is_contiguous():raise ValueError('actual original GQA8/1 RoPE shape')
        if tuple(row['positions'].shape)!=(1,) or str(row['positions'].dtype)!='torch.int64':raise ValueError('actual original B1 positions')
        if tuple(row['cos_sin'].shape)[1]!=d or row['cos_sin'].shape[0]<32768 or str(row['cos_sin'].dtype)!='torch.bfloat16':raise ValueError('actual original BF16 RoPE cache')
    return True

def _run(rows,config,bundle,output):
    import torch
    validate_metadata(rows,config)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    runtime=bundle.runtime
    if runtime._is_compiled:raise ValueError('fresh real uncompiled runtime required')
    from retained import inventory,load_cpu
    retained_inventory=inventory();retained=load_cpu(retained_inventory)
    records=[];outputs={};references={};native={};inputs={}
    def attach(name,t):
        if t.device.type!='cuda':raise ValueError('admitted original CUDA tensor required')
        return runtime.attach_input(t,name)
    def out(name,like):
        t=torch.empty_like(like);outputs[name]=t;return attach(name,t)
    def add_record(name,kind,t,ref,actual,strict):
        references[name]=ref;native[name]=actual
        records.append({'name':name,'kind':kind,'native_bit_exact_required':strict})
    for layer in (0,15):
        prefix=f'language_model.model.layers.{layer}';label='layer'+str(layer)
        norm=rows[prefix+'.pre_feedforward_layernorm'];linear=rows[prefix+'.mlp.gate_up_proj'];gelu=rows[prefix+'.mlp.act_fn']
        if not torch.equal(norm['native'],linear['x']) or not torch.equal(linear['native'],gelu['x']):raise ValueError('captured native operation chain is not the same B1 invocation')
        x=attach(label+'_norm_x',norm['x']);w=attach(label+'_norm_w',norm['weight']);y=out(label+'_norm',norm['native'])
        runtime.gemma4_rmsnorm_layer(x,w,y)
        normalized=(norm['x'].double()*torch.rsqrt(norm['x'].double().square().mean(-1,keepdim=True)+1e-6)).to(torch.bfloat16)
        ref=(normalized.double()*norm['weight'].double())
        add_record(label+'_norm','ordinary_rmsnorm',norm['x'],ref,norm['native'],True)
        weight=attach(label+'_linear_w',linear['weight']);linear_x=attach(label+'_linear_x',linear['x'])
        linear_y=out(label+'_linear',linear['native']);runtime.gemma4_linear_layer(linear_x,weight,linear_y)
        ref=linear['x'].double()@linear['weight'].double().t()
        add_record(label+'_linear','original_bf16_linear',linear['x'],ref,linear['native'],False)
        # Same real native norm input also drives a genuine dependent task chain.
        chain_linear=out(label+'_chain_linear',linear['native']);runtime.gemma4_linear_layer(y,weight,chain_linear)
        chain_gelu=out(label+'_chain_gelu',gelu['native']);runtime.gemma4_elementwise_layer(6,chain_linear,chain_gelu)
        gelu_x=attach(label+'_gelu_x',gelu['x']);gelu_y=out(label+'_gelu',gelu['native']);runtime.gemma4_elementwise_layer(6,gelu_x,gelu_y)
        gate,up=gelu['x'].double().chunk(2,-1)
        ref_staged=torch.nn.functional.gelu(gate,approximate='tanh').to(torch.bfloat16).double()*up
        ref_fused=torch.nn.functional.gelu(gate,approximate='tanh')*up
        dispatch=gelu['dispatch']
        # Actual output bit check is unconditional. Both references retained;
        # do not infer CUDA fused arithmetic from forward_native source.
        if dispatch not in ('GeluAndMul.forward_native','GeluAndMul.forward_cuda'):raise ValueError('unverified native GELU dispatch: '+dispatch)
        ref=ref_staged
        add_record(label+'_gelu','gelu_tanh_mul',gelu['x'],ref,gelu['native'],True)
        references[label+'_gelu_staged_diagnostic']=ref_staged
        references[label+'_gelu_fused_diagnostic']=ref_fused
        add_record(label+'_chain_linear','dependent_linear',norm['x'],linear['x'].double()@linear['weight'].double().t(),linear['native'],False)
        add_record(label+'_chain_gelu','dependent_gelu',norm['x'],ref,gelu['native'],False)
        inputs[label]={'norm_x':norm['x'],'norm_weight':norm['weight'],'linear_x':linear['x'],'gelu_x':gelu['x'],'native_dispatch':{'norm':norm['dispatch'],'gelu':dispatch}}
        # Reuse the closed actual-input/reference cache, binding the ORIGINAL
        # live weight only after its represented BF16 bytes match that receipt.
        cached=retained[layer]
        weight_sha=hashlib.sha256(linear['weight'].detach().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
        if weight_sha!=cached['weight_sha256']:raise ValueError('actual native weight differs from closed original checkpoint')
        retained_x=cached['x'].to(device=linear['x'].device)
        retained_name=label+'_retained_linear'
        retained_y=out(retained_name,linear['native'])
        runtime.gemma4_linear_layer(attach(retained_name+'_x',retained_x),weight,retained_y)
        add_record(retained_name,'closed_actual_input_original_bf16_linear',retained_x,cached['reference'].to(device=retained_x.device),cached['native'].to(device=retained_x.device),False)
        inputs[label]['retained_x']=retained_x
        inputs[label]['original_weight_sha256']=weight_sha
        inputs[label]['retained_snapshot_sha256']=cached['snapshot_sha256']
    for layer,d in ((0,256),(4,512)):
        row=rows[f'language_model.model.layers.{layer}.self_attn.rotary_emb'];label='rope'+str(d)
        cache=attach(label+'_cache',row['cos_sin'][:32768]);position=attach(label+'_position',row['positions'])
        p=int(row['positions'].item())
        if not 0<=p<32768:raise ValueError('original 32K position bound')
        cosine,sine=row['cos_sin'][p].double().chunk(2,-1)
        for key in ('q','k'):
            name=label+'_'+key;x=attach(name+'_x',row[key]);y=out(name,row[key+'_out']);runtime.gemma4_rope_layer(x,cache,position,y,d)
            heads=row[key].double().reshape(1,-1,d);left,right=heads.chunk(2,-1)
            ref=torch.cat((left*cosine-right*sine,right*cosine+left*sine),-1).reshape_as(row[key])
            add_record(name,'neox_proportional_rope',row[key],ref,row[key+'_out'],True)
        inputs[label]={'q':row['q'],'k':row['k'],'positions':row['positions'],'cos_sin_selected':row['cos_sin'][p],'native_dispatch':row['dispatch']}
    runtime.compile(output_dir=str(output/'compiled'))
    bundle.prepare_trace(str(output.resolve()/'e2b_actual_numerical_chain'));bundle.run_onepass()
    def metrics(candidate,ref):
        difference=(candidate.double()-ref).abs();rms=ref.square().mean().sqrt().clamp_min(1e-30)
        return {'relative_l2':float(difference.norm()/ref.norm().clamp_min(1e-30)),'max_error_over_reference_rms':float(difference.max()/rms),'finite':bool(torch.isfinite(candidate).all())}
    passed=True
    for record in records:
        name=record['name'];candidate=outputs[name];ref=references[name];actual=native[name]
        record['candidate_FP64']=metrics(candidate,ref);record['native_FP64']=metrics(actual,ref)
        record['native_BF16_mismatches']=int((candidate.view(torch.int16)!=actual.view(torch.int16)).sum())
        m=record['candidate_FP64'];record['passed']=m['finite'] and m['relative_l2']<=.01 and m['max_error_over_reference_rms']<=.1 and (not record['native_bit_exact_required'] or record['native_BF16_mismatches']==0)
        passed=passed and record['passed']
        # Keep represented activations/native/candidate/reference; original weights
        # remain owned by original model and source-pinned checkpoint/state.
        torch.save({'candidate':candidate.cpu(),'native':actual.cpu(),'reference':ref.cpu()},output/(name+'.pt'))
    torch.save({name:{key:(v.cpu() if isinstance(v,torch.Tensor) else v) for key,v in values.items()} for name,values in inputs.items()},output/'actual_inputs.pt')
    report={'passed':passed,'records':records,'retained_inventory':retained_inventory,'limits':{'relative_l2':.01,'max_error_over_reference_rms':.1},'scope':'actual original native B1 inputs and weights through real persistent MPK operations/chain; not model/quality/performance qualification'}
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    if not passed:raise ValueError('unchanged numerical/native-bit screen failed; reject before full model')
    return report


def run(rows,config,bundle,output):
    import torch
    # Captured native forward may run on a different existing stream. The
    # completion event protects cloned actual inputs/outputs before MPK reads.
    with torch.cuda.stream(bundle.stream):
        for row in rows.values():
            if 'producer_event' not in row:raise ValueError('actual native capture completion event absent')
            bundle.stream.wait_event(row['producer_event'])
        return _run(rows,config,bundle,output)
