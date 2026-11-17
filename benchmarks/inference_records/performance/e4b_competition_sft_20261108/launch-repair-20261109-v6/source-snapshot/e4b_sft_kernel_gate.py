"""Represented-input FP64 reference for actual E4B MLP adapters and input VJPs."""
import json


def errors(actual, reference):
    import torch
    a,b=actual.detach().double(),reference.detach().double()
    difference=float((a-b).norm())
    norm=float(b.norm())
    anorm=float(a.norm())
    return dict(relative_l2=difference/max(norm,1e-30),max_abs=float((a-b).abs().max()),
        cosine=float((a*b).sum())/(anorm*norm) if anorm*norm else float(difference==0))


def qualify(model, originals, output, kernels=None):
    import torch
    from torch.nn import functional as F
    from e4b_sft_kernels import text_mlps
    model.train()
    report=dict(scope='Actual42-layer E4B geometry, three depth representatives, nonzero adapter B, exact CT decoded BF16 base weights, BF16 input/dY and explicit BF16 activation boundaries; FP64 matrix/derivative reference. Not a full-decoder FP64 proof or task accuracy.',
        tolerances=dict(forward_relative_l2=.01,gradient_relative_l2=.02,gradient_cosine=.999),layers=[])
    modules=text_mlps(model)
    for index in (0,24,41):
        name,module=modules[index]
        projections=(module.gate_proj,module.up_proj,module.down_proj)
        adapters=[p.active_adapters for p in projections]
        if any(len(a)!=1 for a in adapters):raise ValueError('Gate requires one active adapter')
        pairs=[(p.lora_A[a[0]].weight,p.lora_B[a[0]].weight) for p,a in zip(projections,adapters)]
        params=[x for pair in pairs for x in pair]
        saved=[p.detach().clone() for p in params]
        generator=torch.Generator(device='cuda').manual_seed(1900+index)
        try:
            with torch.no_grad():
                for a,b in pairs:b.normal_(0,.002,generator=generator)
            x=torch.randn(1,65,2560,device='cuda',dtype=torch.bfloat16,generator=generator)*.05
            dy=torch.randn(1,65,2560,device='cuda',dtype=torch.bfloat16,generator=generator)
            dy[:,:59]=0
            weights=[p.get_base_layer().dequantize_weight(torch.bfloat16).detach().double() for p in projections]
            reference_parameters=[p.detach().double().requires_grad_(True) for p in params]
            reference_x=x.detach().clone().requires_grad_(True)
            scales=[p.scaling[a[0]] for p,a in zip(projections,adapters)]
            def linear(value,which):
                a,b=reference_parameters[2*which:2*which+2]
                base=(value.double()@weights[which].t()).to(torch.bfloat16)
                adapter=(value.double()@a.t())@b.t()*scales[which]
                return (base.double()+adapter).to(torch.bfloat16)
            gate=linear(reference_x,0)
            up=linear(reference_x,1)
            activated=F.gelu(gate.double(),approximate='tanh').to(torch.bfloat16)
            middle=(activated.double()*up.double()).to(torch.bfloat16)
            reference=linear(middle,2)
            reference_grads=torch.autograd.grad(reference,(reference_x,*reference_parameters),dy)
            results={}
            for kind,function in (('native',originals.get(name,module.forward)),('candidate',module.forward)):
                argument=x.detach().clone().requires_grad_(True)
                if kernels is not None:kernels['enabled']=kind=='candidate'
                tf32_before=dict((kernels or {}).get('tf32_stats',{}))
                actual=function(argument)
                grads=torch.autograd.grad(actual,(argument,*params),dy)
                forward=errors(actual,reference)
                gradients=[errors(a,b) for a,b in zip(grads,reference_grads)]
                passed=(forward['relative_l2']<=.01 and all(g['relative_l2']<=.02 and g['cosine']>=.999 for g in gradients))
                tf32_after=dict((kernels or {}).get('tf32_stats',{}))
                if (kernels or {}).get('tf32') and kind=='candidate':
                    passed=passed and tf32_after.get('forward_calls',0)>tf32_before.get('forward_calls',0) and tf32_after.get('backward_calls',0)>tf32_before.get('backward_calls',0) and tf32_after.get('last_precision')=='high' and tf32_after.get('last_allow_tf32') is True
                results[kind]=dict(grad_fn=type(actual.grad_fn).__name__,forward=forward,gradients=dict(zip(('X','gate_A','gate_B','up_A','up_B','down_A','down_B'),gradients)),tf32_stats=tf32_after,passed=passed)
            report['layers'].append(dict(name=name,results=results))
        finally:
            with torch.no_grad():
                for parameter,value in zip(params,saved):parameter.copy_(value)
            model.zero_grad(set_to_none=True)
            if kernels is not None:kernels['enabled']=True
        del weights,reference_parameters,reference_grads,reference,reference_x,grads,actual
    report['passed']=all(r['results'][kind]['passed'] for r in report['layers'] for kind in ('native','candidate'))
    output.write_text(json.dumps(report,indent=2)+'\n')
    assert json.loads(output.read_text())==report
    if not report['passed']:raise ValueError('MLP output/input/adapter gradient FP64 gate failed; see '+str(output))
    return report


def qualify_full(model, rows, pad, kernels, backward, output):
    """Compare all adapter gradients at the same nonzero-adapter model state."""
    import torch
    selected=[min((r for r in rows if r['kind']=='action'),key=lambda r:r['token_count'])]
    summaries=[r for r in rows if r['kind']=='summary']
    if summaries:selected.append(min(summaries,key=lambda r:r['token_count']))
    parameters=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    saved_b=[(p,p.detach().clone()) for n,p in parameters if '.lora_B.' in n]
    cpu_rng,cuda_rng=torch.get_rng_state(),torch.cuda.get_rng_state()
    generator=torch.Generator(device='cuda').manual_seed(1917)
    report=dict(scope='Same model, real action/summary windows, identical nonzero adapters and RNG; all trainable gradients. Complements operation-level FP64 gates; not long-run task accuracy.',
        tolerances=dict(nll_absolute=.01,gradient_relative_l2=.05,gradient_cosine=.999),windows=[])
    model.train()
    try:
        trained=bool(torch.stack([p.detach().ne(0).any() for p,_ in saved_b]).any())
        report['adapter_state']='Actual restored nonzero adapters' if trained else 'Fresh zero-B initialization temporarily perturbed to std0.0002'
        with torch.no_grad():
            if not trained:
                for parameter,_ in saved_b:parameter.normal_(0,.0002,generator=generator)
        for row in selected:
            result={}
            tail_delta={}
            tf32_evidence={}
            for enabled in (False,True):
                kernels['enabled']=enabled
                if 'tail' in kernels:kernels['tail']['enabled']=enabled
                model.zero_grad(set_to_none=True)
                torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(cuda_rng)
                before={n:s.get('forward_pruned_rows',0) for n,s in kernels.get('tail',{}).get('layers',{}).items()}
                tf32_before=dict(kernels.get('tf32_stats',{}))
                nll=backward(model,[row],pad,'cuda',1,32768)
                tf32_after=dict(kernels.get('tf32_stats',{}))
                tf32_evidence['candidate' if enabled else 'native']=dict(
                    forward_calls=tf32_after.get('forward_calls',0)-tf32_before.get('forward_calls',0),
                    backward_calls=tf32_after.get('backward_calls',0)-tf32_before.get('backward_calls',0),
                    last_precision=tf32_after.get('last_precision'),last_allow_tf32=tf32_after.get('last_allow_tf32'),
                    restored_precision=torch.get_float32_matmul_precision())
                if enabled:
                    tail_delta={n:s.get('forward_pruned_rows',0)-before[n] for n,s in kernels.get('tail',{}).get('layers',{}).items()}
                gradients={n:p.grad.detach().cpu().clone() for n,p in parameters}
                result['candidate' if enabled else 'native']=(nll,gradients)
            native,candidate=result['native'],result['candidate']
            diagnostics={n:errors(candidate[1][n],native[1][n]) for n,_ in parameters}
            passed=(abs(candidate[0]-native[0])<=.01 and all(d['relative_l2']<=.05 and d['cosine']>=.999 for d in diagnostics.values()))
            if 'tail' in kernels:passed=passed and sum(tail_delta.values())>0
            if kernels.get('tf32'):
                active=tf32_evidence['candidate'];inactive=tf32_evidence['native']
                passed=passed and active['forward_calls']>0 and active['backward_calls']>0 and active['last_precision']=='high' and active['last_allow_tf32'] is True and active['restored_precision']=='highest' and inactive['forward_calls']==inactive['backward_calls']==0
            report['windows'].append(dict(kind=row['kind'],tokens=row['token_count'],targets=row['target_tokens'],
                native_nll=native[0],candidate_nll=candidate[0],gradients=diagnostics,tail_pruned_rows=tail_delta,tf32_evidence=tf32_evidence,passed=passed))
        report['passed']=all(r['passed'] for r in report['windows'])
    finally:
        kernels['enabled']=True
        if 'tail' in kernels:kernels['tail']['enabled']=True
        with torch.no_grad():
            for parameter,value in saved_b:parameter.copy_(value)
        model.zero_grad(set_to_none=True)
        torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(cuda_rng)
    output.write_text(json.dumps(report,indent=2)+'\n')
    assert json.loads(output.read_text())==report
    if not report['passed']:raise ValueError('Full model adapter gradient gate failed; see '+str(output))
    return report


def qualify_attention(model, output):
    """E4B-sized suffix SDPA and dQ/dK/dV against represented-input FP32."""
    import inspect
    import torch
    from transformers.models.gemma4.modeling_gemma4 import ALL_ATTENTION_FUNCTIONS
    attentions=[m for n,m in model.named_modules() if n.endswith('.self_attn') and '.language_model.layers.' in n]
    report=dict(scope='Actual E4B attention provider and head geometry; BF16 Q/K/V/dY, explicit offset causal/local masks, highest-precision FP32 reference. Not full-model quality.',
        tolerances=dict(forward_relative_l2=.01,gradient_relative_l2=.02,gradient_cosine=.999),cases=[])
    precision=torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        for index in (24,29):
            module=attentions[index]
            interface=ALL_ATTENTION_FUNCTIONS.get_interface(module.config._attn_implementation,None)
            for length in (65,513):
                cut=length-17
                generator=torch.Generator(device='cuda').manual_seed(1900+index+length)
                d=module.head_dim
                q=torch.randn(1,8,length,d,device='cuda',dtype=torch.bfloat16,generator=generator)
                k=torch.randn(1,2,length,d,device='cuda',dtype=torch.bfloat16,generator=generator)
                v=torch.randn(1,2,length,d,device='cuda',dtype=torch.bfloat16,generator=generator)
                dy=torch.randn(q.shape,device='cuda',dtype=q.dtype,generator=generator);dy[:,:,:cut]=0
                positions=torch.arange(length,device='cuda')
                mask=positions[:,None]>=positions[None,:]
                window=module.sliding_window
                if window:mask &= positions[:,None]-positions[None,:]<window
                reference_inputs=[x.float().requires_grad_(True) for x in (q,k,v)]
                rq,rk,rv=reference_inputs
                scores=(rq@rk.repeat_interleave(4,dim=1).transpose(-1,-2))*module.scaling
                reference=torch.softmax(scores.masked_fill(~mask,float('-inf')),dim=-1)@rv.repeat_interleave(4,dim=1)
                reference_grads=torch.autograd.grad(reference,reference_inputs,dy.float())
                cases={}
                for suffix in (False,True):
                    arguments=[x.detach().clone().requires_grad_(True) for x in (q,k,v)]
                    query=arguments[0][:,:,cut:] if suffix else arguments[0]
                    explicit=mask[cut:] if suffix else mask
                    actual=interface(module,query,arguments[1],arguments[2],explicit[None,None],dropout=0.,scaling=module.scaling,is_causal=False)[0].transpose(1,2)
                    gradients=torch.autograd.grad(actual,arguments,dy[:,:,cut:] if suffix else dy)
                    forward=errors(actual,reference[:,:,cut:] if suffix else reference)
                    checks=[errors(a,b) for a,b in zip(gradients,reference_grads)]
                    passed=forward['relative_l2']<=.01 and all(c['relative_l2']<=.02 and c['cosine']>=.999 for c in checks)
                    cases['suffix' if suffix else 'full']=dict(forward=forward,gradients=dict(zip(('Q','K','V'),checks)),passed=passed)
                report['cases'].append(dict(layer=index,length=length,cut=cut,head_dim=d,window=window,provider=inspect.getsourcefile(interface),results=cases))
        report['passed']=all(c['results'][kind]['passed'] for c in report['cases'] for kind in ('full','suffix'))
    finally:torch.set_float32_matmul_precision(precision)
    output.write_text(json.dumps(report,indent=2)+'\n')
    assert json.loads(output.read_text())==report
    if not report['passed']:raise ValueError('Suffix attention FP32 forward/gradient gate failed; see '+str(output))
    return report
