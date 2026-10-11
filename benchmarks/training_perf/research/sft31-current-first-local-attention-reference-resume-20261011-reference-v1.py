"""FP32 ideal causal attention and its common forward derivative, no eager imports."""


def reference(torch, q, k, v, incoming, window, scale=1.0):
    if (q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype
            or incoming.dtype != q.dtype or q.shape[0] != 1 or k.shape != v.shape
            or q.shape[1] != 32 or q.shape[2] != k.shape[2]
            or tuple(incoming.shape) != (1, q.shape[2], 32, q.shape[3])
            or (q.shape[3], k.shape[1], window) not in ((256, 16, 1024), (512, 4, None))
            or scale != 1.0):
        raise ValueError('Same represented local/global Gemma QKV/gO/mask/scale contract')
    length, dim, groups = q.shape[2], q.shape[3], 32 // k.shape[1]
    if any(x.device != q.device for x in (k, v, incoming)):
        raise ValueError('Same device, no input staging inside reference')
    if any((torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)):
        raise ValueError('FP32 reference excludes TF32 and reduced-precision reductions')
    # At most one real KV group and one original1024-query block is materialized.
    # BF16 represented inputs convert exactly to FP32; no FP64 dispatch.
    y = torch.empty((1, length, 32, dim), dtype=torch.float32, device=q.device)
    dq = torch.zeros_like(q, dtype=torch.float32)
    dk = torch.zeros_like(k, dtype=torch.float32)
    dv = torch.zeros_like(v, dtype=torch.float32)
    lse = torch.empty((1, 32, length), dtype=torch.float32, device=q.device)
    probability_rows = 0
    for start in reversed(range(0, length, 1024)):
        end = min(start + 1024, length)
        kstart = 0 if window is None else max(0, start - window + 1)
        qp = torch.arange(start, end, device=q.device)[:, None]
        kp = torch.arange(kstart, end, device=q.device)[None, :]
        allowed = kp <= qp
        if window is not None:
            allowed &= kp > qp - window
        for head in reversed(range(k.shape[1])):
            begin, stop = head * groups, (head + 1) * groups
            Q = q[0, begin:stop, start:end].float()
            K = k[0, head, kstart:end].float()
            V = v[0, head, kstart:end].float()
            G = incoming[0, start:end, begin:stop].permute(1, 0, 2).float()
            logits = torch.matmul(Q, K.transpose(0, 1)) * scale
            logits.masked_fill_(~allowed[None], float('-inf'))
            P = torch.softmax(logits, dim=-1)
            Y = torch.matmul(P, V)
            y[0, start:end, begin:stop].copy_(Y.permute(1, 0, 2))
            lse[0, begin:stop, start:end].copy_(torch.logsumexp(logits, dim=-1))
            dP = torch.matmul(G, V.transpose(0, 1))
            dS = P * (dP - (P * dP).sum(dim=-1, keepdim=True))
            # Absolute query0 has exactly one key. The ideal Jacobian is exactly0.
            if start == 0:
                dS[:, 0].zero_()
            dq[0, begin:stop, start:end].copy_(torch.matmul(dS, K) * scale)
            for replica in reversed(range(groups)):
                dk[0, head, kstart:end].add_(torch.matmul(dS[replica].transpose(0, 1), Q[replica]) * scale)
                dv[0, head, kstart:end].add_(torch.matmul(P[replica].transpose(0, 1), G[replica]))
            probability_rows += groups * (end - start)
    return dict(Y=y, gQ=dq, gK=dk, gV=dv, lse=lse, probability_rows=probability_rows,
        scope='One FP32 mathematical forward and its three-input VJP. Rounded BF16 public forward is a boundary diagnostic; no derivative of BF16 quantization is claimed.')


def errors(torch, observed, ref):
    """Predeclared diagnostic policy; qualification requires independent oracle certainty."""
    actual, reference = observed.float(), ref.float()
    error = (actual - reference).abs()
    finite = bool(torch.isfinite(actual).all().item() and torch.isfinite(reference).all().item())
    rms = reference.square().mean().sqrt()
    rounded = reference.to(torch.bfloat16)
    direction = torch.full_like(rounded, float('inf'))
    ulp = (torch.nextafter(rounded, direction).float() - rounded.float()).abs()
    # Reuse historical2-BF16-ULP+32FP32-eps allowance; expose failed counts/outliers.
    limit = 2 * ulp + 32 * torch.finfo(torch.float32).eps * rms
    failed = error > limit
    flat = reference.reshape(-1, reference.shape[-1])
    delta = (actual - reference).reshape_as(flat)
    row_norm = flat.square().sum(-1).sqrt()
    row_error = delta.square().sum(-1).sqrt()
    row_floor = 32 * torch.finfo(torch.float32).eps * rms * reference.shape[-1] ** 0.5
    row_limit = 0.01 * row_norm + row_floor
    norm = reference.square().sum().sqrt()
    rel = delta.square().sum().sqrt() / torch.clamp(norm, min=torch.finfo(torch.float32).tiny)
    selected = failed.nonzero()[:32]
    return dict(finite=finite, relative_L2=float(rel.item()), maximum_absolute_error=float(error.max().item()),
        coordinate_failures=int(failed.sum().item()), row_failures=int((row_error > row_limit).sum().item()),
        zero_reference_coordinate_nonzero=int(((reference == 0) & (actual != 0)).sum().item()),
        first32_outliers=[dict(index=i.tolist(), observed=float(actual[tuple(i)].item()),
            reference=float(reference[tuple(i)].item()), limit=float(limit[tuple(i)].item())) for i in selected],
        diagnostic_screen_pass=finite and float(rel.item()) <= 0.005 and not bool(failed.any().item())
            and not bool((row_error > row_limit).any().item()),
        policy='Historical0.5%componentL2/1%row/2BF16ULP+32FP32epsRMS; zero discrepancies reported separately. This is a diagnostic screen, not a newly earned numerical/training tolerance.',
        FP32_oracle_error_certified=False, numerical_qualified=False)
