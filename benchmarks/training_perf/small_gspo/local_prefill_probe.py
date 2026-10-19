"""Actual actor local-prefill operation gate; no model binding or backward change."""
import statistics


def validate_mask(torch, mask, query, key, *, window=512):
    batch, heads, length, dim = query.shape
    key_length = key.shape[2]
    if (window not in (None, 512) or batch not in (1, 2) or heads != 8
            or dim != (256 if window else 512) or length <= 512
            or key.shape != (batch, 1, key_length, dim) or key_length < length
            or window and key_length != length or mask is None
            or mask.ndim != 4 or mask.shape[0] not in (1, batch)
            or mask.shape[1] not in (1, heads) or mask.shape[-2:] != (length, key_length)):
        raise ValueError('Full unpadded E2B prefill required')
    keys = torch.arange(key_length, device=query.device)[None, :]
    for start in range(0, length, 1024):
        stop = min(length, start+1024)
        rows = torch.arange(start, stop, device=query.device)[:, None]
        expected = keys <= rows
        if window:
            expected = expected & (keys > rows-window)
        expected = expected[None, None]
        actual = mask[..., start:stop, :]
        if actual.dtype != torch.bool:
            if not bool(((actual == 0) | torch.isneginf(actual)
                         | (actual == torch.finfo(actual.dtype).min)).all()):
                raise ValueError('Soft attention bias is not supported')
            actual = actual == 0
        if not bool((actual == expected).all()):
            raise ValueError('Actual prefill mask differs from the causal prefix/window')


def flash(torch, query, key, value, *, repeat):
    length = query.shape[2]
    if repeat:
        key, value = [t.repeat_interleave(8, 1) for t in (key, value)]
    output, *_ = torch.ops.aten._flash_attention_forward(query.transpose(1, 2),
        key.transpose(1, 2), value.transpose(1, 2), None, None, length, length,
        0., True, False, scale=1., window_size_left=511, window_size_right=0)
    return output.transpose(1, 2)


def run(torch, query, key, value, mask, output):
    import e2b_local_attention
    validate_mask(torch, mask, query, key)
    length = query.shape[2]
    selected = [0, 511, 512, 513, length//2, length-1]
    reference = []
    for position in selected:
        first = max(0, position-511)
        q = query[:, :, position:position+1].cpu().double()
        k, v = [t[:, :, first:position+1].cpu().double() for t in (key, value)]
        reference.append((q@k.transpose(-1, -2)).softmax(-1)@v)
    reference = torch.cat(reference, 2)
    methods = dict(native=lambda: e2b_local_attention.attention(torch, query, key, value, mask, 1.),
        repeated_flash=lambda: flash(torch, query, key, value, repeat=True),
        grouped_flash=lambda: flash(torch, query, key, value, repeat=False))
    values = {name: call() for name, call in methods.items()}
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
        selected_rows=selected, mask_contract='Every entry verified equal to causal512', record=record),
        output/'actual-local-prefill.pt')
    if not record['passed']:
        raise ValueError('Actual actor local-prefill gate failed: '+str(record))
    del values
    timing = {}
    for name, call in methods.items():
        for _ in range(2):
            call()
        torch.cuda.synchronize()
        samples = []
        for _ in range(5):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            result = call()
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop))
            del result
        timing[name] = dict(cuda_ms=samples, median_ms=statistics.median(samples))
    record['timing'] = timing
    return record
