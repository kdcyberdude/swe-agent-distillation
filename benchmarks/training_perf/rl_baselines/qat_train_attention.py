"""Aligned storage for the native factory25 learner attention mask."""


def aligned_bias(torch, allowed, dtype=None):
    dtype=torch.float32 if dtype is None else dtype
    alignment=8 if dtype==torch.bfloat16 else 4
    columns = (allowed.shape[-1] + alignment-1) // alignment * alignment
    storage = torch.zeros((*allowed.shape[:-1], columns), dtype=dtype, device=allowed.device)
    bias = storage[..., :allowed.shape[-1]]
    bias.masked_fill_(~allowed, float('-inf'))
    return bias[None, None]


def cpu_saved_tensors(torch):
    native = torch.autograd.graph.save_on_cpu(pin_memory=False)
    def pack(tensor):
        preserve = (tensor.dtype == torch.float32 and tensor.ndim == 4 and
            tensor.shape[-1] % 4 != 0 and tensor.stride(-1) == 1 and tensor.stride(-2) % 4 == 0)
        if not preserve:
            return False, native.pack_hook(tensor)
        selection = tuple(slice(0,1) if stride == 0 else slice(None) for stride in tensor.stride())
        compact = tensor[selection]
        stored = torch.empty_strided(compact.shape,compact.stride(),dtype=tensor.dtype,device='cpu')
        stored.copy_(compact)
        return True, (tensor.device,stored,tensor.shape)
    def unpack(packed):
        preserve, value = packed
        if not preserve:
            return native.unpack_hook(value)
        device, tensor, shape = value
        restored = torch.empty_strided(tensor.shape,tensor.stride(),dtype=tensor.dtype,device=device)
        return restored.copy_(tensor).expand(shape)
    return torch.autograd.graph.saved_tensors_hooks(pack,unpack)


def aligned_attend(torch, query, key, value, q_start, k_start, window, scaling,bf16=False):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers.integrations.sdpa_attention import repeat_kv
    qp = torch.arange(q_start, q_start + query.shape[2], device=query.device)[:, None]
    kp = torch.arange(k_start, k_start + key.shape[2], device=query.device)[None, :]
    allowed = kp <= qp
    if window is not None:
        allowed &= kp > qp - window
    dtype=torch.bfloat16 if bf16 else torch.float32
    bias = aligned_bias(torch, allowed,dtype)
    groups = query.shape[1] // key.shape[1]
    kv_chunk = min(4, max(1, 8 // groups))
    pieces = []
    for start in range(0, key.shape[1], kv_chunk):
        end = min(start + kv_chunk, key.shape[1])
        q = query[:, start*groups:end*groups].to(dtype)
        k = repeat_kv(key[:, start:end].to(dtype), groups)
        v = repeat_kv(value[:, start:end].to(dtype), groups)
        inference = not torch.is_grad_enabled()
        # The installed efficient kernel's no-grad path left a partial final
        # query block unwritten in the retained129-row full-backend gate.
        # Request its gradient-capable forward, then retire this private graph.
        # This private graph is consumed immediately by the streamed VJP (or
        # discarded by its forward). CPU packing would materialize broadcast
        # KV views and allocate fresh repeated CUDA copies on unpacking while
        # the original operands are still live. Keep those saved views here;
        # the outer decoder activations retain their CPU offload policy.
        with torch.autograd.graph.saved_tensors_hooks(lambda t:t.detach(),lambda t:t), \
                torch.enable_grad(), sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            if inference:
                q = q.detach().requires_grad_()
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v,
                attn_mask=bias, dropout_p=0., scale=scaling, is_causal=False)
        if inference:
            out = out.detach()
        pieces.append(out.to(query.dtype))
    return torch.cat(pieces, dim=1)


def qualify(torch, device,bf16=False):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from gemma_tiled_efficient_training_v4 import _attend
    cases = []
    for dim, heads in [(512,4), (256,16)]:
        for q_len, k_len, window in [(256,512,None),(257,513,None),(17,1037,1024)]:
            offset = k_len - q_len
            q = torch.randn(1,32,q_len,dim,device=device,dtype=torch.bfloat16)/dim**.25
            k = torch.randn(1,heads,k_len,dim,device=device,dtype=torch.bfloat16)/dim**.25
            v = torch.randn_like(k)
            incoming = torch.randn_like(q)
            qp = torch.arange(offset,k_len,device=device)[:,None]
            kp = torch.arange(k_len,device=device)[None,:]
            mask = kp <= qp
            if window is not None: mask &= kp > qp-window
            def reference(a,b,c):
                with sdpa_kernel([SDPBackend.MATH]):
                    return torch.nn.functional.scaled_dot_product_attention(a,b.repeat_interleave(32//heads,1),
                        c.repeat_interleave(32//heads,1),attn_mask=mask[None,None],scale=1.,dropout_p=0.)
            inputs = [x.detach().double().requires_grad_() for x in [q,k,v]]
            ref = reference(*inputs)
            ref_grad = torch.autograd.grad(ref, inputs, incoming.double())
            comparisons = {}
            functions = [('candidate',lambda *a: aligned_attend(torch,*a,bf16=bf16))]
            if k_len % 4 == 0:
                functions.insert(0,('native',_attend))
            else:
                # The retained failure proves native backward rejects these strides.
                # Keep its forward as the represented-value control.
                native = _attend(q,k.float(),v.float(),offset,0,window,1.)
                candidate = aligned_attend(torch,q,k.float(),v.float(),offset,0,window,1.)
                if not torch.equal(native,candidate):
                    raise ValueError('Aligned mask changed native represented forward')
            for name, fn in functions:
                operands = [x.detach().requires_grad_() for x in [q,k,v]]
                with cpu_saved_tensors(torch):
                    out = fn(operands[0],operands[1].float(),operands[2].float(),offset,0,window,1.)
                    grads = torch.autograd.grad(out, operands, incoming)
                rows = []
                for actual, target in zip([out,*grads],[ref,*ref_grad],strict=True):
                    difference = (actual.double()-target).abs()
                    relative = float((difference.norm()/target.norm()).detach())
                    rows.append(dict(relative_l2=relative,max_absolute_error=float(difference.max().detach()),
                        finite=bool(torch.isfinite(actual).all()),passed=relative<=.02))
                comparisons[name] = rows
            passed = all(r['finite'] and r['passed'] for rows in comparisons.values() for r in rows)
            cases.append(dict(head_dim=dim,query_heads=32,kv_heads=heads,window=window,
                query_tokens=q_len,key_tokens=k_len,query_offset=offset,relative_l2_limit=.02,
                native_backward_supported=k_len%4==0,mask_values_and_token_lengths_unchanged=True,
                candidate_precision='BF16 SDPA' if bf16 else 'FP32 SDPA',
                pageable_CPU_offload_roundtrip_included=True,
                forward_and_QKV_VJPs= comparisons,passed=passed))
            if not passed: raise ValueError('Native/grouped learner attention failed FP64 gate: '+str(cases[-1]))
    return cases


def install(torch, audit, gpu_kv=False,bf16=False):
    import gemma_tiled_efficient_training_v4 as native
    import gemma_tiled_efficient_training_v8 as backward
    audit['qat_learner_aligned_mask_gate'] = qualify(torch, 'cuda',bf16)
    original = native._attend
    original_heads = backward.BACKWARD_QUERY_HEAD_CHUNK
    original_backward = backward._ReleasedInputsBackward
    def attend(*args):
        return aligned_attend(torch, *args,bf16=bf16)
    def fp32_attend(*args):
        return aligned_attend(torch,*args)
    native._attend = attend
    try:
        candidate=None
        if gpu_kv:
            import qat_actor_native_marlin_linear_v4 as marlin
            import qat_gpu_kv
            def report(ctx,q,k,v,stage):
                if ctx.layer_index < 0:return
                import os,time
                from pathlib import Path
                from common import write
                output=Path(os.environ['RL_BASELINE_OUTPUT_ROOT'])/'run'/('rank'+os.environ['RANK'])
                write(output/'attention-progress.json',dict(layer=ctx.layer_index,stage=stage,
                    query_shape=list(q.shape),key_shape=list(k.shape),value_shape=list(v.shape),
                    window=ctx.window,monotonic_seconds=time.monotonic(),
                    cuda_allocated_bytes=torch.cuda.memory_allocated(),
                    cuda_reserved_bytes=torch.cuda.memory_reserved()))
            candidate=qat_gpu_kv.create(backward,marlin.clear_native_marlin_gpu_cache,report)
        audit['qat_learner_backward_head_gate'] = qualify_backward(torch, backward, 'cuda',candidate,
            fp32_attend if bf16 else None,attend)
        backward.BACKWARD_QUERY_HEAD_CHUNK = 2
        if candidate:
            backward._ReleasedInputsBackward=candidate
            audit['qat_learner_KV_accumulation_device']='CUDA; one KV head; native FP32 additions; query gradient stays CPU'
        audit['qat_learner_SDPA_precision']='BF16' if bf16 else 'FP32'
    except BaseException:
        native._attend = original
        backward.BACKWARD_QUERY_HEAD_CHUNK = original_heads
        backward._ReleasedInputsBackward = original_backward
        raise
    def restore():
        if native._attend is not attend: raise ValueError('Learner SDPA binding changed unexpectedly')
        native._attend = original
        backward.BACKWARD_QUERY_HEAD_CHUNK = original_heads
        backward._ReleasedInputsBackward = original_backward
    return restore


def qualify_backward(torch, backend, device, candidate=None,native_attend=None,candidate_attend=None):
    from types import SimpleNamespace
    from torch.nn.attention import SDPBackend, sdpa_kernel
    cases=[]
    original_heads=backend.BACKWARD_QUERY_HEAD_CHUNK
    original_backward=backend._ReleasedInputsBackward
    import gemma_tiled_efficient_training_v4 as kernel
    original_attend=kernel._attend
    try:
        for dim, heads, window in [(512,4,None),(256,16,64)]:
            values=[torch.randn(1,h,129,dim,device=device,dtype=torch.bfloat16)/dim**.25
                    for h in [32,heads,heads]]
            incoming=torch.randn(1,129,32,dim,device=device,dtype=torch.bfloat16)
            inputs=[x.double().requires_grad_() for x in values]
            qp=torch.arange(129,device=device)[:,None];kp=qp.T
            allowed=kp<=qp
            if window:allowed &= kp>qp-window
            with sdpa_kernel([SDPBackend.MATH]):
                reference=torch.nn.functional.scaled_dot_product_attention(inputs[0],
                    inputs[1].repeat_interleave(32//heads,1),inputs[2].repeat_interleave(32//heads,1),
                    attn_mask=allowed,scale=1.).transpose(1,2)
            gradients=torch.autograd.grad(reference,inputs,incoming.double())
            comparisons={}
            for name,chunk in [('native4',4),('candidate2',2)]:
                backend.BACKWARD_QUERY_HEAD_CHUNK=chunk
                backend._ReleasedInputsBackward=candidate if name=='candidate2' and candidate else original_backward
                kernel._attend=(native_attend or original_attend) if name=='native4' else (candidate_attend or original_attend)
                inputs=[x.detach().requires_grad_() for x in values]
                module=SimpleNamespace(is_causal=True,sliding_window=window,num_key_value_groups=32//heads)
                with cpu_saved_tensors(torch):
                    output,_=backend.tiled_attention_forward(module,*inputs,backend.TrainingMask(129,window),
                        scaling=1.,is_causal=True)
                    forward_copy=output.detach().cpu().clone()
                    actual_gradients=torch.autograd.grad(output,inputs,incoming)
                rows=[]
                for actual,target in zip([output,*actual_gradients],[reference,*gradients],strict=True):
                    relative=float(((actual.double()-target).norm()/target.norm()).detach())
                    rows.append(dict(relative_l2=relative,finite=bool(torch.isfinite(actual).all()),passed=relative<=.02))
                comparisons[name]=rows
            passed=all(r['finite'] and r['passed'] for rows in comparisons.values() for r in rows)
            cases.append(dict(head_dim=dim,kv_heads=heads,query_heads=32,tokens=129,window=window,
                relative_l2_limit=.02,original_head_chunk=4,candidate_head_chunk=2,
                forward_and_QKV_VJPs=comparisons,pageable_CPU_offload_roundtrip_included=True,passed=passed))
            cases[-1]['candidate_KV_accumulation_device']='CUDA' if candidate else 'CPU'
            cases[-1]['native_precision']='FP32'
            if not passed:
                import os
                from pathlib import Path
                destination=Path(os.environ['RL_BASELINE_OUTPUT_ROOT'])/'run'/('rank'+os.environ['RANK'])
                torch.save(dict(operands=[v.cpu() for v in values],incoming=incoming.cpu(),
                    reference=reference.detach().cpu(),native_or_candidate=forward_copy,
                    after_backward=output.detach().cpu(),case=cases[-1]),destination/'learner-backward-gate-failure.pt')
                raise ValueError('Two-head learner backward failed FP64 gate: '+str(cases[-1]))
    finally:
        backend.BACKWARD_QUERY_HEAD_CHUNK=original_heads
        backend._ReleasedInputsBackward=original_backward
        kernel._attend=original_attend
    return cases
