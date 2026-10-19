"""Actual actor global-prefill mask elimination with the native efficient kernel."""
import statistics


def run(torch, query, key, value, mask, output):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from local_prefill_probe import validate_mask
    validate_mask(torch, mask, query, key, window=None)
    length = query.shape[2]
    selected = [0, 511, 512, 513, length//2, length-1]
    reference = []
    for position in selected:
        q = query[:, :, position:position+1].cpu().double()
        k, v = [t[:, :, :position+1].cpu().double() for t in (key, value)]
        reference.append((q@k.transpose(-1, -2)).softmax(-1)@v)
    reference = torch.cat(reference, 2)
    def attention(causal):
        k, v = [t[:, :, :length] if causal else t for t in (key, value)]
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            return torch.nn.functional.scaled_dot_product_attention(query,
                k.repeat_interleave(8, 1), v.repeat_interleave(8, 1),
                attn_mask=None if causal else mask, is_causal=causal, dropout_p=0., scale=1.)
    values = dict(native=attention(False), causal=attention(True))
    rows = []
    for name, tensor in values.items():
        actual = tensor[:, :, selected].cpu().double()
        error = actual-reference
        rms = max(float(reference.square().mean().sqrt()), 1e-30)
        relative = float(error.norm())/max(float(reference.norm()), 1e-30)
        native = values['native'].float()
        full_delta = float((tensor.float()-native).norm())/max(float(native.norm()), 1e-30)
        finite = bool(torch.isfinite(tensor).all())
        row = dict(provider=name, finite=finite, fp64_selected_relative_l2=relative,
            maximum_error_over_reference_rms=float(error.abs().max())/rms,
            full_output_relative_l2_against_native=full_delta)
        row['passed'] = finite and relative <= .01 and row['maximum_error_over_reference_rms'] <= .25 and full_delta <= .02
        rows.append(row)
    record = dict(shape=list(query.shape), key_shape=list(key.shape), selected_rows=selected,
        actual_actor_inputs=True, complete_mask_validated=True, comparisons=rows,
        passed=all(r['passed'] for r in rows),
        tolerances_declared_before_evaluation=dict(fp64_selected_relative_l2=.01,
            maximum_error_over_reference_rms=.25, full_output_relative_l2_against_native=.02))
    torch.save(dict(query=query.cpu(), key=key.cpu(), value=value.cpu(),
        outputs={name:t.cpu() for name,t in values.items()}, reference=reference,
        selected_rows=selected, mask_contract='Every entry verified equal to causal prompt prefix', record=record),
        output/'actual-global-prefill.pt')
    if not record['passed']:
        raise ValueError('Actual actor global-prefill gate failed: '+str(record))
    del values
    timing = {}
    for name, causal in [('native', False), ('causal', True)]:
        for _ in range(2):
            attention(causal)
        torch.cuda.synchronize()
        samples = []
        for _ in range(5):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            result = attention(causal)
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop))
            del result
        timing[name] = dict(cuda_ms=samples, median_ms=statistics.median(samples))
    record['timing'] = timing
    return record
