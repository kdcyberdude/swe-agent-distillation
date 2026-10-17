"""Full native routing with checkpointed expert chunks and FP64 VJP gates."""
CHUNK = 512


def native_checkpoint(function,*args):
    import torch
    from torch.utils import checkpoint as module
    # Unsloth replaces the global checkpoint with a model/runtime-specific
    # offload wrapper. Only our inner chunks use the saved pristine function
    # and an explicit input-storage policy; outer model checkpoints stay native.
    original=getattr(module,'_unsloth_pristine_checkpoint',module.checkpoint)
    if original.__module__!='torch.utils.checkpoint' or original.__name__!='checkpoint':
        raise ValueError('Cannot identify pristine PyTorch checkpoint')
    # The pristine checkpoint's input saver runs before its inner hook that
    # drops intermediates. Offload only those inputs, including during an
    # outer Unsloth checkpoint replay; keep loss transforms outside the hooks.
    with torch.autograd.graph.save_on_cpu(pin_memory=False):
        return original(function,*args,use_reentrant=False,preserve_rng_state=False)


def install_offload(torch,model,audit):
    from functools import wraps
    original=model.forward
    # save_on_cpu also copies frozen weights and their transposed views. Nested
    # checkpoints can repeatedly pack those operands, exhausting host RAM.
    parameter_storage={p.untyped_storage().data_ptr() for p in
        [*model.parameters(),*model.buffers()] if p.device.type=='cuda'}
    statistics=dict(calls=0,offloaded_bytes=0,resident_parameter_bytes=0)
    def pack(tensor):
        detached=tensor.detach()
        if tensor.device.type!='cuda':
            return tensor.device,detached
        size=tensor.numel()*tensor.element_size()
        if tensor.untyped_storage().data_ptr() in parameter_storage:
            statistics['resident_parameter_bytes']+=size
            return tensor.device,detached
        statistics['offloaded_bytes']+=size
        # Pageable copies release their storage after backward instead of
        # retaining a potentially large pool in the pinned host allocator.
        return tensor.device,detached.to('cpu')
    def unpack(saved):
        device,tensor=saved
        return tensor.to(device)
    @wraps(original)
    def forward(*args,**kwargs):
        # Accelerate rebinds the original function during unwrap; original is
        # already bound, so consume only its extra leading module argument.
        while args and args[0] is model:
            args=args[1:]
        if not torch.is_grad_enabled():
            return original(*args,**kwargs)
        # End hooks before GRPO's torch.func loss transform. The model graph
        # retains its packed activations for ordinary backward/recomputation.
        statistics['calls']+=1
        with torch.autograd.graph.saved_tensors_hooks(pack,unpack):
            return original(*args,**kwargs)
    model.forward=forward
    audit['learner_saved_tensors_on_cpu']=dict(scope='model forward only; activations only; pageable CPU copies',
        parameter_storage_count=len(parameter_storage),statistics=statistics)
    def restore():
        model.forward=original
    return restore


def chunked(torch,module,hidden,chunk=CHUNK):
    flat=hidden.reshape(-1,hidden.shape[-1])
    _,scores,indices=module.router(flat)
    pieces=[native_checkpoint(module.experts,flat[start:start+chunk],indices[start:start+chunk],
                       scores[start:start+chunk])
            for start in range(0,len(flat),chunk)]
    return torch.cat(pieces,dim=0).reshape_as(hidden),scores


def qualify(torch,module,original,output):
    from unsloth_zoo.temporary_patches import moe_utils as moe
    expert=module.experts; wrappers=[]
    while hasattr(expert,'base_layer'):
        if hasattr(expert,'lora_A'):
            wrappers.append(expert)
        expert=expert.base_layer
    if len(wrappers)!=2:
        raise ValueError('Expected original gate/up and down expert LoRA wrappers')
    params=[(name,p) for name,p in module.named_parameters() if p.requires_grad]
    if len(params)!=4:
        raise ValueError('Expected four original expert LoRA factors')
    backups={name:p.detach().clone() for name,p in params if 'lora_B' in name}
    # Nonzero B exercises both A/B derivatives; restore exact seeded state.
    generator=torch.Generator(device=0).manual_seed(993)
    try:
        with torch.no_grad():
            for name,p in params:
                if name in backups:
                    p.copy_(torch.randn(p.shape,device=p.device,dtype=p.dtype,generator=generator)*.001)
        hidden=module.router.weight.shape[-1]
        x=(torch.randn(1,2048,hidden,device=0,dtype=torch.bfloat16,generator=generator)*.1).requires_grad_()
        incoming=torch.randn(x.shape,device=0,dtype=x.dtype,generator=generator)*.01
        with torch.enable_grad():
            native,_=original(x)
            native_grad=torch.autograd.grad(native,[x,*[p for _,p in params]],incoming)
            candidate,_=chunked(torch,module,x)
            candidate_grad=torch.autograd.grad(candidate,[x,*[p for _,p in params]],incoming)
        with torch.no_grad():
            logits,scores,indices=module.router(x.reshape(-1,hidden))
            model_type=getattr(expert,'_unsloth_model_type',None)
            def weight(name,kind):
                raw=moe._get_base_weight(getattr(expert,name),torch.bfloat16).cpu()
                return moe.preprocess_weight(raw,kind,hidden,model_type,experts_module=expert).double()
            w1,w2=weight('gate_up_proj','gate_up'),weight('down_proj','down')
        xd=x[0].detach().cpu().double().requires_grad_()
        raw_ref={id(p):p.detach().cpu().double().requires_grad_() for _,p in params}
        represented={id(p):raw_ref[id(p)]+(p.detach().bfloat16().cpu().double()-raw_ref[id(p)].detach()) for _,p in params}
        factors={}
        for wrapper in wrappers:
            a,b=wrapper.lora_A['default'].weight,wrapper.lora_B['default'].weight
            key=getattr(wrapper,'parameter_name',None)
            extracted=getattr(expert,'_unsloth_lora_extractor_fn',None)
            args=(wrapper,represented[id(a)],represented[id(b)],wrapper.scaling['default'],expert.num_experts)
            if extracted is not None:
                first,second,scaling,_=extracted(*args)
            else:
                first,second,scaling,_=moe.extract_moe_lora_weights_for_grouped_mm(*args,experts_module=expert)
            factors[key]=(first,second,scaling)
            actual=moe._extract_lora_from_wrapper(wrapper,experts_module=expert)
            if not torch.equal(first.detach(),actual[0].detach().bfloat16().cpu().double()) or not torch.equal(second.detach(),actual[1].detach().bfloat16().cpu().double()):
                raise ValueError('FP64 reference does not use the represented native LoRA layout')
        if set(factors)!= {'gate_up_proj','down_proj'}:
            raise ValueError('Cannot identify native expert parameter layouts: '+str(list(factors)))
        indices=indices.cpu()
        routed=xd@module.router.weight.detach().cpu().double().T+module.router.bias.detach().cpu().double()
        routed=routed+(logits.detach().cpu().double()-routed.detach())
        exact_scores=torch.softmax(routed.gather(1,indices),dim=-1)
        exact_scores=exact_scores+(scores.detach().cpu().double()-exact_scores.detach())
        ref=torch.zeros_like(xd)
        a1,b1,s1=factors['gate_up_proj'];a2,b2,s2=factors['down_proj']
        bias1,bias2=expert.gate_up_proj_bias.detach().cpu().double(),expert.down_proj_bias.detach().cpu().double()
        for e in range(expert.num_experts):
            token,slot=torch.where(indices==e)
            if not len(token):continue
            projected=xd[token]@w1[e]+((xd[token]@a1[e])@b1[e])*s1+bias1[e]
            gate,up=projected[:,::2].clamp(max=expert.limit),projected[:,1::2].clamp(-expert.limit,expert.limit)
            inter=(up+1)*gate*torch.sigmoid(gate*expert.alpha)
            value=inter@w2[e]+((inter@a2[e])@b2[e])*s2+bias2[e]
            ref=ref.index_add(0,token,value*exact_scores[token,slot,None])
        ref_grad=torch.autograd.grad(ref,[xd,*[raw_ref[id(p)] for _,p in params]],incoming[0].cpu().double())
        records=[]
        for label,a,b,r in [('forward',native[0],candidate[0],ref.detach()),
                            *[(name,a,b,r) for name,a,b,r in zip(['input_vjp',*[n for n,_ in params]],native_grad,candidate_grad,ref_grad)]]:
            a,b,r=a.detach().cpu().double().reshape(-1),b.detach().cpu().double().reshape(-1),r.detach().reshape(-1)
            denominator=max(float(r.norm()),1e-30)
            error=(b-r).abs()
            native_error=float((a-r).norm())/denominator;candidate_error=float(error.norm())/denominator
            delta=float((a-b).norm())/max(float(a.norm()),1e-30)
            finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
            passed=finite and native_error<=.03 and candidate_error<=.03 and delta<=.02
            records.append(dict(name=label,native_vs_fp64=native_error,candidate_vs_fp64=candidate_error,
                candidate_vs_native=delta,max_absolute_error=float(error.max()),
                p99_absolute_error=float(torch.quantile(error,.99)),finite=finite,passed=passed))
        record=dict(passed=all(r['passed'] for r in records),chunk=CHUNK,tokens=2048,nonzero_B_probe=True,
            tolerances_declared_before_evaluation=dict(forward_and_vjp_vs_fp64=.03,candidate_vs_native=.02),comparisons=records)
        torch.save(dict(input=x.detach().cpu(),incoming=incoming.cpu(),native=native.detach().cpu(),
            candidate=candidate.detach().cpu(),reference=ref.detach(),native_grad=[g.cpu() for g in native_grad],
            candidate_grad=[g.cpu() for g in candidate_grad],reference_grad=[g.detach() for g in ref_grad],
            parameters={name:p.detach().cpu() for name,p in params},router_logits=logits.detach().cpu(),
            routing_scores=scores.detach().cpu(),routing_indices=indices),output/'gpt-expert-training-gate.pt')
        if not record['passed']:
            raise ValueError('Checkpointed expert forward/VJP qualification failed: '+str(record))
        return record
    finally:
        with torch.no_grad():
            for name,p in params:
                if name in backups:
                    p.copy_(backups[name])
                    if not torch.equal(p,backups[name]):raise ValueError('Seeded LoRA B restore failed')


def install(torch,model,audit,output):
    modules=[m for m in model.modules() if type(m).__name__=='GptOssMLP']
    if len(modules)!=24:raise ValueError('Expected24 original expert layers')
    audit['gpt_expert_training_gate']=qualify(torch,modules[0],modules[0].forward,output)
    saved=[]
    for module in modules:
        original=module.forward
        def routed(hidden,_module=module,_original=original):
            return chunked(torch,_module,hidden) if torch.is_grad_enabled() else _original(hidden)
        saved.append((module,original));module.forward=routed
    audit['gpt_expert_training_chunk']=CHUNK
    audit['gpt_inner_checkpoint']='pristine PyTorch nonreentrant with pageable saved inputs; outer Unsloth checkpoint policy retained'
    def restore():
        for module,original in saved:module.forward=original
    return restore
