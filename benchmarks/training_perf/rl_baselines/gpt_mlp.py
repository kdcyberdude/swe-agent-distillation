"""Token chunks for original GPT-OSS inference MLP; learner stays original."""
CHUNK = 512


def chunked(torch, module, original, hidden, chunk=CHUNK):
    if torch.is_grad_enabled() or hidden.shape[1] <= chunk:
        return original(hidden)
    flat = hidden.reshape(-1,hidden.shape[-1])
    # Preserve the original full router GEMM: token tiling there can change
    # near-tied BF16 top-k choices. Only independent expert work is chunked.
    _, scores, indices = module.router(flat)
    pieces = [module.experts(flat[start:start+chunk],indices[start:start+chunk],scores[start:start+chunk])
              for start in range(0,len(flat),chunk)]
    return torch.cat(pieces,dim=0).reshape_as(hidden), scores


def qualify(torch, module, output):
    """Actual first-layer weights, represented BF16 input and FP64 expert math.

    Routing is held to the installed router's selected represented scores.
    Native versus chunked comparison also checks the complete router output.
    This introduces no inference backward; native learner remains untouched.
    """
    from unsloth_zoo.temporary_patches.moe_utils import _get_base_weight, preprocess_weight
    expert = module.experts
    while hasattr(expert, 'base_layer'):
        expert = expert.base_layer
    if any(bool(torch.count_nonzero(p)) for name,p in module.named_parameters() if 'lora_B' in name):
        raise ValueError('Preflight requires the unchanged zero-B initialization')
    torch.manual_seed(9192)
    hidden = module.router.weight.shape[-1]
    with torch.no_grad():
        x = torch.randn(1,1024,hidden,device=0,dtype=torch.bfloat16)*.25
        native, routing = module(x)
        candidate, candidate_routing = chunked(torch,module,module.forward,x)
        _, scores, indices = module.router(x.reshape(-1,hidden))
        xd, scores, indices = x[0].cpu().double(), scores.cpu().double(), indices.cpu()
        model_type = getattr(expert,'_unsloth_model_type',None)
        def weight(name,kind):
            raw = _get_base_weight(getattr(expert,name),torch.bfloat16).cpu()
            return preprocess_weight(raw,kind,hidden,model_type,experts_module=expert).double()
        w1, w2 = weight('gate_up_proj','gate_up'), weight('down_proj','down')
        b1, b2 = expert.gate_up_proj_bias.cpu().double(), expert.down_proj_bias.cpu().double()
        reference = torch.zeros_like(xd)
        for e in range(expert.num_experts):
            token, slot = torch.where(indices==e)
            if not len(token):
                continue
            projected = xd[token] @ w1[e] + b1[e]
            gate = projected[:,::2].clamp(max=expert.limit)
            up = projected[:,1::2].clamp(-expert.limit,expert.limit)
            inter = (up+1)*gate*torch.sigmoid(gate*expert.alpha)
            value = (inter @ w2[e]+b2[e])*scores[token,slot,None]
            reference.index_add_(0,token,value)
        comparisons = {}
        for name,value in [('native',native[0]),('candidate',candidate[0])]:
            error = (value.cpu().double()-reference).abs()
            relative = float(error.norm()/reference.norm())
            comparisons[name] = dict(relative_l2=relative,limit=.03,
                max_absolute_error=float(error.max()),p99_absolute_error=float(torch.quantile(error.flatten(),.99)),
                finite=bool(torch.isfinite(value).all()),passed=relative<=.03)
        delta = float((candidate.float()-native.float()).norm()/native.float().norm())
        router_delta = float((candidate_routing.float()-routing.float()).norm()/routing.float().norm())
        passed = all(c['finite'] and c['passed'] for c in comparisons.values()) and delta<=.02 and router_delta<=.005
        record = dict(passed=passed,chunk=CHUNK,sequence=1024,hidden=hidden,experts=expert.num_experts,
            against_fp64=comparisons,candidate_vs_native_relative_l2=delta,router_relative_l2=router_delta,
            inference_only=True,routing_reference='Installed represented selected indices/scores; expert arithmetic FP64',
            tolerances_declared_before_evaluation=dict(expert_forward=.03,chunk_vs_native=.02,router=.005))
        torch.save(dict(input=x.cpu(),native=native.cpu(),candidate=candidate.cpu(),reference=reference),
                   output/'gpt-mlp-retained-input.pt')
        if not passed:
            raise ValueError('Original GPT-OSS MLP token-chunk qualification failed: '+str(record))
    return record


def install(torch, model, audit, output):
    modules = [m for m in model.modules() if type(m).__name__=='GptOssMLP']
    if len(modules)!=24:
        raise ValueError('Expected original24 GPT-OSS MLP layers')
    audit['gpt_mlp_forward_gate'] = qualify(torch,modules[0],output)
    saved = []
    for module in modules:
        original = module.forward
        def routed(hidden_states,_original=original,_module=module):
            return chunked(torch,_module,_original,hidden_states)
        saved.append((module,original))
        module.forward = routed
    audit['gpt_mlp_token_chunk'] = CHUNK
    def restore():
        for module,original in saved:
            module.forward = original
    return restore
