"""Opt-in BF16 accumulation control confined to native head backward."""


def wrap(torch, original, record):
    state = dict(enabled=True, forward_calls=0, backward_calls=0,
                 active=False, restored=False, scope='Native head backward only; original forward/body/actor precision')
    record['head_backward_precision'] = state
    pending = []
    previous = None

    def scoped(*args, **kwargs):
        nonlocal previous
        hidden = args[0] if args else kwargs['hidden_states']
        output = original(*args, **kwargs)
        state['forward_calls'] += 1
        if not output.requires_grad:
            return output
        assert hidden.requires_grad and not state['active']
        handles = []

        def enter(gradient):
            nonlocal previous
            assert not state['active'], 'Only one native current-policy head graph may be active'
            previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            state['active'] = True
            return gradient

        def leave(gradient):
            assert state['active']
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous
            state['active'] = False
            state['backward_calls'] += 1
            for handle in handles:
                handle.remove()
                pending.remove(handle)
            return gradient

        handles.extend((output.register_hook(enter), hidden.register_hook(leave)))
        pending.extend(handles)
        return output

    def restore():
        if state['active']:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous
            state['active'] = False
            state['aborted_backward_restored'] = True
        for handle in pending:
            handle.remove()
        pending.clear()
        state['restored'] = True

    return scoped, restore
