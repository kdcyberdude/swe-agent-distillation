"""GSPO attention candidate using the resident SFT primitives, with fresh gates."""
def validate_batch(torch, inputs):
    prompt, completion = inputs['prompt_mask'], inputs['completion_mask']
    if prompt.shape[0] != 1 or not bool(prompt.bool().all()) or completion.shape[0] != 1:
        raise ValueError('One unpadded prompt and one right-padded response required')
    count = int(completion.sum())
    if count < 1 or not bool(completion[0, :count].bool().all()) or bool(completion[0, count:].any()):
        raise ValueError('Completion mask must be a nonempty contiguous prefix')


def qualify(torch, q, k, v, incoming, local, operations, output, label):
    """Actual represented prefix and incoming VJP; tolerances fixed before use."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    count = min(577 if local else 128, q.shape[2])
    operands = [x.detach()[:, :, :count].contiguous().requires_grad_() for x in (q, k, v)]
    gradient = incoming.detach()[:, :count].transpose(1, 2).contiguous()
    positions = torch.arange(count, device=q.device)
    mask = (positions[:, None] >= positions[None, :])[None, None]
    if local:
        mask = mask & ((positions[:, None]-positions[None, :]) < 512)[None, None]
    with torch.enable_grad(), sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
        native = torch.nn.functional.scaled_dot_product_attention(operands[0],
            operands[1].repeat_interleave(8, 1), operands[2].repeat_interleave(8, 1),
            attn_mask=mask, dropout_p=0., scale=1.)
        ng = torch.autograd.grad(native, operands, gradient)
        op = operations[0](mask) if local else operations[1]
        candidate = op(*operands).transpose(1, 2)
        cg = torch.autograd.grad(candidate, operands, gradient)
    reference_inputs = [x.detach().cpu().double().requires_grad_() for x in operands]
    with torch.enable_grad():
        rq, rk, rv = reference_inputs
        reference = ((rq @ rk.repeat_interleave(8, 1).transpose(-1, -2)).masked_fill(
            ~mask.cpu(), float('-inf'))).softmax(-1) @ rv.repeat_interleave(8, 1)
        rg = torch.autograd.grad(reference, reference_inputs, gradient.cpu().double())
    comparisons = []
    for name, a, b, r in [('forward', native, candidate, reference),
                          *zip(('query_vjp', 'key_vjp', 'value_vjp'), ng, cg, rg)]:
        a, b, r = [x.detach().cpu().double().flatten() for x in (a, b, r)]
        scale = max(float(r.norm()), 1e-30)
        error = (b-r).abs()
        row = dict(name=name, native_relative_l2=float((a-r).norm())/scale,
            candidate_relative_l2=float(error.norm())/scale,
            candidate_native_relative_l2=float((a-b).norm())/max(float(a.norm()), 1e-30),
            maximum_absolute_error=float(error.max()), p99_absolute_error=float(torch.quantile(error, .99)))
        tolerance = .02 if name == 'forward' else .03
        row['passed'] = (bool(torch.isfinite(a).all() and torch.isfinite(b).all())
            and row['native_relative_l2'] <= tolerance and row['candidate_relative_l2'] <= tolerance
            and row['candidate_native_relative_l2'] <= tolerance)
        comparisons.append(row)
    torch.save(dict(query=operands[0].detach().cpu(), key=operands[1].detach().cpu(),
        value=operands[2].detach().cpu(), incoming=gradient.cpu(), native=native.detach().cpu(),
        candidate=candidate.detach().cpu(), reference=reference.detach(), native_grad=[x.cpu() for x in ng],
        candidate_grad=[x.cpu() for x in cg], reference_grad=[x.detach() for x in rg]), output / (label+'-gate.pt'))
    record = dict(actual_represented_inputs=True, actual_incoming_gradient=True,
        incoming_nonzero=bool(gradient.abs().sum()),
        prefix_tokens=count, geometry=list(q.shape), comparisons=comparisons,
        tolerances_declared_before_evaluation=dict(forward=.02, vjp=.03),
        passed=all(r['passed'] for r in comparisons))
    if not record['passed']:
        raise ValueError('Actual-input attention gate failed: ' + str(record))
    return record


def install(torch, result, output, *, retain_full=False, provider='bmm'):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    import small_sft_flash_attention
    original = ALL_ATTENTION_FUNCTIONS['sdpa']
    if provider == 'bmm':
        import small_sft_bmm_attention as implementation
    elif provider == 'score':
        import small_sft_score_attention as implementation
    else:
        raise ValueError('Unqualified global attention provider')
    global_op = implementation.create(torch, enabled=True)
    local_op = lambda mask: small_sft_flash_attention.create(torch, mask=mask, enabled=True)
    state = dict(learner=False, provider=provider, local_calls=0, global_calls=0, gates={}, gate_attempts=[])
    result['optimized_attention'] = state
    pending = set()
    def routed(module, q, k, v, mask, dropout=0., scaling=None, **kwargs):
        if not (state['learner'] and q.shape[0] == 1 and q.shape[2] == k.shape[2]):
            return original(module, q, k, v, mask, dropout=dropout, scaling=scaling, **kwargs)
        if (q.shape[1] != 8 or k.shape[1] != 1 or v.shape != k.shape
                or scaling != 1. or dropout != 0. or q.dtype != torch.bfloat16):
            raise ValueError('Fixed E2B BF16 causal attention contract required')
        local = module.is_sliding
        label = 'local' if local else 'global'
        state[label+'_calls'] += 1
        # validate_batch establishes a contiguous valid prefix. Future PAD keys
        # cannot affect any valid query; their output gradients are zero.
        op = local_op(mask) if local else global_op
        value = op(q, k, v)
        if (not state['gates'].get(label, {}).get('incoming_nonzero', False)
                and label not in pending and value.requires_grad):
            pending.add(label)
            def check(incoming):
                record = qualify(torch, q, k, v, incoming, local,
                    (local_op, global_op), output, label+'-attempt'+str(len(state['gate_attempts'])))
                state['gate_attempts'].append(dict(kind=label, **record))
                state['gates'][label] = record
                if retain_full and not local and record['incoming_nonzero'] and 'full_input' not in state:
                    path = output / 'actual-global-attention.pt'
                    torch.save(dict(query=q.detach().cpu(), key=k.detach().cpu(), value=v.detach().cpu(),
                        incoming=incoming.detach().cpu(), local=False, scale=1.,
                        actual_nonzero_learner_gradient=True), path)
                    state['full_input'] = str(path)
                pending.discard(label)
                return incoming
            value.register_hook(check)
        return value, None
    ALL_ATTENTION_FUNCTIONS['sdpa'] = routed
    def restore():
        if ALL_ATTENTION_FUNCTIONS['sdpa'] is not routed:
            raise RuntimeError('Owned GSPO attention binding changed')
        ALL_ATTENTION_FUNCTIONS['sdpa'] = original
    return state, restore
