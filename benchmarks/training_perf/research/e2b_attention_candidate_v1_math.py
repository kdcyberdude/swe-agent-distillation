"""Same-input attention references and prespecified FP32 cancellation bounds."""
import torch


def gamma(n):
    u = 2. ** -24
    return n * u / (1 - n * u)


def fp32_attention(q, k, v):
    return ((q.float() @ k.float().transpose(-1, -2)).softmax(-1) @ v.float()).to(q.dtype)


def reference(q, k, v, upstream):
    q, k, v, g = [x.double() for x in (q, k, v, upstream)]
    scores = q @ k.transpose(-1, -2); p = scores.softmax(-1); y = p @ v
    dp = g @ v.transpose(-1, -2); mean = (p * dp).sum(-1, keepdim=True)
    centered = dp - mean; ds = p * centered
    values = {'Y': y, 'gQ': ds @ k, 'gK': (ds.transpose(-1, -2) @ q).sum(0, keepdim=True),
        'gV': (p.transpose(-1, -2) @ g).sum(0, keepdim=True)}
    aq, ak, av, ag = [x.abs() for x in (q, k, v, g)]
    es = gamma(256) * (aq @ ak.transpose(-1, -2))
    # Ratio bound for softmax under independently bounded score errors;
    # eight u for exp/div/subtract, gamma122 for the denominator sum.
    ep = p * torch.expm1(es + es.max(-1, keepdim=True).values) + (gamma(122) + 8 * 2**-24) * p
    ey = ep @ av + gamma(122) * ((p + ep) @ av)
    edp = gamma(256) * (ag @ av.transpose(-1, -2))
    emean = (ep * (dp.abs() + edp) + p * edp).sum(-1, keepdim=True)
    emean += gamma(122) * ((p + ep) * (dp.abs() + edp)).sum(-1, keepdim=True)
    ec = edp + emean + 2**-24 * (dp.abs() + mean.abs() + edp + emean)
    eds = (p + ep) * ec + ep * centered.abs() + 2**-24 * (p + ep) * (centered.abs() + ec)
    eq = eds @ ak + gamma(122) * ((ds.abs() + eds) @ ak)
    ek_heads = eds.transpose(-1, -2) @ aq + gamma(1) * ((ds.abs() + eds).transpose(-1, -2) @ aq)
    ev_heads = ep.transpose(-1, -2) @ ag + gamma(1) * ((p + ep).transpose(-1, -2) @ ag)
    magnitudes = {'Y': p @ av, 'gQ': ds.abs() @ ak,
        'gK': (ds.abs().transpose(-1, -2) @ aq).sum(0, keepdim=True),
        'gV': (p.transpose(-1, -2) @ ag).sum(0, keepdim=True)}
    bounds = {'Y': ey, 'gQ': eq,
        'gK': ek_heads.sum(0, keepdim=True) + gamma(8) * (magnitudes['gK'] + ek_heads.sum(0, keepdim=True)),
        'gV': ev_heads.sum(0, keepdim=True) + gamma(8) * (magnitudes['gV'] + ev_heads.sum(0, keepdim=True))}
    return values, magnitudes, bounds


def assess(actual, ref, magnitude, propagated_bound):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from contraction_accuracy_probe import rounded_bf16, ordered_bits, percentiles
    actual = actual.double(); err = (actual - ref).abs(); rounded = rounded_bf16(ref)
    spacing = torch.pow(2., torch.floor(torch.log2(rounded.double().abs())).clamp_min(-126) - 7)
    rms = ref.square().mean().sqrt(); row_rms = ref.square().mean(-1).sqrt(); row_error = err.square().mean(-1).sqrt()
    strict = 1.5 * spacing + 1e-6 * rms
    cancellation = 1.5 * spacing + torch.maximum(propagated_bound, 1e-6 * rms)
    row_limit = .0045 * row_rms + 1e-6 * rms
    strict_bad, aware_bad, row_bad = err > strict, err > cancellation, row_error > row_limit
    flat = (err / cancellation).flatten().topk(min(16, err.numel())).indices
    coords = [list(map(int, torch.unravel_index(i, err.shape))) for i in flat]
    def detail(index):
        t = tuple(index); r = float(ref[t]); cond = float(magnitude[t] / ref[t].abs()) if r else None
        return {'index': index, 'reference': r, 'actual': float(actual[t]), 'abs_error': float(err[t]),
            'strict_limit': float(strict[t]), 'cancellation_limit': float(cancellation[t]),
            'FP32_propagated_bound': float(propagated_bound[t]), 'condition': cond}
    finite = bool(torch.isfinite(actual).all())
    return {'strict_original_pass': finite and not bool(strict_bad.any()) and not bool(row_bad.any()),
        'cancellation_aware_pass': finite and not bool(aware_bad.any()) and not bool(row_bad.any()),
        'strict_element_failures': int(strict_bad.sum()), 'aware_element_failures': int(aware_bad.sum()),
        'row_failures': row_bad.nonzero().tolist(), 'elements': ref.numel(), 'finite': finite,
        'relative_RMSE': float(err.square().mean().sqrt() / rms),
        'cosine': float((actual.flatten() @ ref.flatten()) / (actual.norm() * ref.norm())),
        'absolute_error': percentiles(err), 'error_over_global_RMS': percentiles(err / rms),
        'BF16_steps_from_ideal_rounding': percentiles((ordered_bits(actual.to(torch.bfloat16)) - ordered_bits(rounded)).abs().double()),
        'propagated_FP32_bound_over_global_RMS': percentiles(propagated_bound / rms),
        'all_strict_outliers': [detail(i) for i in strict_bad.nonzero().tolist()],
        'all_aware_outliers': [detail(i) for i in aware_bad.nonzero().tolist()], 'worst_aware_ratio': [detail(i) for i in coords],
        'row_RMSE': row_error.tolist(), 'row_reference_RMS': row_rms.tolist(), 'row_limit': row_limit.tolist(),
        'nearzero_reference_entries': int((ref.abs() <= 1e-6 * rms).sum())}
