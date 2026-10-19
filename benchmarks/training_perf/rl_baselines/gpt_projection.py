"""Checkpoint native attention output projections in bounded token chunks."""
CHUNK=1024


def chunked(torch,original,x):
    if not torch.is_grad_enabled() or x.shape[-2]<=CHUNK:
        return original(x)
    from gpt_train import native_checkpoint
    return torch.cat([native_checkpoint(original,p)
                      for p in x.split(CHUNK,dim=-2)],dim=-2)


def qualify(torch,module,output):
    base=module.get_base_layer();a=module.lora_A['default'].weight;b=module.lora_B['default'].weight
    if getattr(module.lora_dropout['default'],'p',0)!=0:
        raise ValueError('Native output projection must have zero dropout')
    backup=b.detach().clone();generator=torch.Generator(device=0).manual_seed(996)
    try:
        with torch.no_grad():
            b.copy_(torch.randn(b.shape,device=b.device,dtype=b.dtype,generator=generator)*.001)
        x=(torch.randn(1,2048,base.weight.shape[1],device=0,dtype=torch.bfloat16,generator=generator)*.1).requires_grad_()
        incoming=torch.randn(1,2048,base.weight.shape[0],device=0,dtype=x.dtype,generator=generator)*.01
        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            native=module(x);ng=torch.autograd.grad(native,[x,a,b],incoming)
            candidate=chunked(torch,module.forward,x);cg=torch.autograd.grad(candidate,[x,a,b],incoming)
        xd=x.detach().cpu().double().requires_grad_();ad=a.detach().cpu().double().requires_grad_();bd=b.detach().cpu().double().requires_grad_()
        ar=ad+(a.detach().bfloat16().cpu().double()-ad.detach())
        br=bd+(b.detach().bfloat16().cpu().double()-bd.detach())
        reference=xd@base.weight.detach().bfloat16().cpu().double().T
        if base.bias is not None:reference=reference+base.bias.detach().bfloat16().cpu().double()
        reference=reference+((xd@ar.T)@br.T)*module.scaling['default']
        rg=torch.autograd.grad(reference,[xd,ad,bd],incoming.cpu().double())
        comparisons=[]
        for name,n,c,r in [('forward',native,candidate,reference),
                           *zip(['input_vjp','lora_A_vjp','lora_B_vjp'],ng,cg,rg)]:
            n,c,r=[t.detach().cpu().double().reshape(-1) for t in (n,c,r)]
            denominator=max(float(r.norm()),1e-30);error=(c-r).abs()
            ne=float((n-r).norm())/denominator;ce=float(error.norm())/denominator
            delta=float((n-c).norm())/max(float(n.norm()),1e-30)
            finite=bool(torch.isfinite(n).all() and torch.isfinite(c).all())
            comparisons.append(dict(name=name,native_vs_fp64=ne,candidate_vs_fp64=ce,candidate_vs_native=delta,
                finite=finite,max_absolute_error=float(error.max()),p99_absolute_error=float(torch.quantile(error,.99)),
                passed=finite and ne<=.03 and ce<=.03 and delta<=.02))
        record=dict(passed=all(c['passed'] for c in comparisons),chunk=CHUNK,nonzero_B_probe=True,
            tolerances_declared_before_evaluation=dict(native_and_candidate_vs_fp64=.03,candidate_vs_native=.02),comparisons=comparisons)
        torch.save(dict(input=x.detach().cpu(),incoming=incoming.cpu(),native=native.detach().cpu(),
            candidate=candidate.detach().cpu(),reference=reference.detach(),native_grad=[g.cpu() for g in ng],
            candidate_grad=[g.cpu() for g in cg],reference_grad=[g.detach() for g in rg],
            base_weight=base.weight.detach().cpu(),base_bias=None if base.bias is None else base.bias.detach().cpu(),
            lora_A=a.detach().cpu(),lora_B=b.detach().cpu()),output/'gpt-output-projection-gate.pt')
        if not record['passed']:raise ValueError('Native output projection forward/VJP qualification failed: '+str(record))
        return record
    finally:
        with torch.no_grad():
            b.copy_(backup)
            if not torch.equal(b,backup):raise ValueError('Output projection seeded B restore failed')


def install(torch,model,audit,output):
    modules=[m for n,m in model.named_modules() if n.endswith('.self_attn.o_proj') and hasattr(m,'lora_A')]
    if len(modules)!=24:raise ValueError('Expected24 original attention output projections')
    audit['gpt_output_projection_gate']=qualify(torch,modules[0],output)
    saved=[]
    for module in modules:
        original=module.forward
        def routed(x,_original=original):return chunked(torch,_original,x)
        saved.append((module,original));module.forward=routed
    def restore():
        for module,original in saved:module.forward=original
    return restore
