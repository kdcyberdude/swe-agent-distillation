"""CPU reference helpers for a fresh, conditional attention error policy.

These bounds are a proposal, not backend qualification: the backend's softmax
and accumulation assumptions must be reviewed before a GPU gate uses them.
No CUDA dispatch or model loading occurs here.
"""
import torch

BF16_U = 2**-8
FP32_U = 2**-24
NORM_LIMITS = {"Y": .01, "gQ": .02, "gK": .02, "gV": .02}


def gamma(length):
    if length * FP32_U >= 1:
        raise ValueError("FP32 reduction bound undefined")
    return length * FP32_U / (1 - length * FP32_U)


def contraction_bounds(q, k, v, incoming, mask):
    """One query head, complete contributing keys, FP64 represented operands.

Return reference and absolute envelopes before GQA aggregation. All tensors
have row-major [queries/keys, dimension] layout. Mask is [queries, keys].
Assumptions: FP32 dots with ordinary rounding, exp relative error <= FP32_U,
BF16 P/dS storage, BF16 output used for delta, and FP32 contractions. Additional
kernel approximations are not covered. Retain bounds as diagnostics until the
actual backend arithmetic is verified against these assumptions.
"""
    q, k, v, incoming = (x.double() for x in (q, k, v, incoming))
    dimension, keys, queries = q.shape[-1], k.shape[0], q.shape[0]
    logits = (q @ k.T).masked_fill(~mask, -torch.inf)
    p = logits.softmax(-1)
    # Each logit error is bounded by gamma_D*sum(abs(q*k)). A common
    # row shift cancels; bounding both numerator and denominator gives exp(2eta).
    eta = (gamma(dimension) * (q.abs() @ k.abs().T)).masked_fill(~mask, 0).amax(-1, keepdim=True)
    softmax_rounding = (1 + FP32_U) / ((1 - FP32_U) * (1 - gamma(keys))) - 1
    p_error = p * ((2 * eta).expm1() + softmax_rounding)
    p_error = p_error + BF16_U * (p + p_error)
    y = p @ v
    y_error = p_error @ v.abs() + gamma(keys) * ((p + p_error) @ v.abs())
    y_error = BF16_U * y.abs() + (1 + BF16_U) * y_error
    dp = incoming @ v.T
    dp_error = gamma(dimension) * (incoming.abs() @ v.abs().T)
    delta = (incoming * y).sum(-1, keepdim=True)
    delta_error = (incoming.abs() * y_error).sum(-1, keepdim=True)
    delta_error += gamma(dimension) * (incoming.abs() * (y.abs() + y_error)).sum(-1, keepdim=True)
    centered = dp - delta
    centered_error = dp_error + delta_error + FP32_U * (dp.abs() + delta.abs() + dp_error + delta_error)
    ds = p * centered
    ds_error = p_error * centered.abs() + (p + p_error) * centered_error
    ds_error += FP32_U * (ds.abs() + ds_error)
    ds_error = BF16_U * ds.abs() + (1 + BF16_U) * ds_error
    ds_error = ds_error.masked_fill(~mask, 0)
    reference = {"Y": y, "gQ": ds @ k, "gK": ds.T @ q, "gV": p.T @ incoming}
    before_round = {
        "gQ": ds_error @ k.abs() + gamma(keys) * ((ds.abs() + ds_error) @ k.abs()),
        "gK": ds_error.T @ q.abs() + gamma(queries) * ((ds.abs() + ds_error).T @ q.abs()),
        "gV": p_error.T @ incoming.abs() + gamma(queries) * ((p + p_error).T @ incoming.abs()),
    }
    bounds = {name: BF16_U * reference[name].abs() + (1 + BF16_U) * error
              for name, error in before_round.items()}
    bounds["Y"] = y_error
    return reference, bounds


def compare(actual, reference, bound, component):
    """Conditional coordinate gate; unchanged norm gate and outlier diagnostic."""
    actual, reference, bound = (x.double() for x in (actual, reference, bound))
    error = (actual-reference).abs()
    rms = reference.square().mean().sqrt()
    norm = reference.norm()
    relative = float(error.norm()/norm) if float(norm) else (0. if not bool(error.any()) else float("inf"))
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(reference).all() and torch.isfinite(bound).all())
    violations = int((error > bound).sum())
    return {"finite": finite, "relative_L2": relative,
            "coordinate_bound_violations": violations,
            "significant_outlier_count": int((error > .05*rms + .02*reference.abs()).sum()),
            "conditional_pass": finite and relative <= NORM_LIMITS[component] and violations == 0,
            "qualification_pass": False}


def singleton_inputs(q, k, v, incoming):
    """Use first actual nonzero incoming row, never an unexamined tail row."""
    indices = incoming.ne(0).flatten(2).any(-1).nonzero()
    if not len(indices):
        raise ValueError("Singleton requires nonzero incoming gradient")
    batch, row = indices[0].tolist()
    if batch != 0 or q.shape[0] != 1:
        raise ValueError("One-document singleton fixture required")
    return q[:, :, :1], k[:, :, :1], v[:, :, :1], incoming[:, row:row+1].contiguous()


def singleton_reference_and_bounds(q, k, v, incoming):
    groups = q.shape[1] // k.shape[1]
    expanded_v = v.repeat_interleave(groups, 1).transpose(1, 2).double()
    go = incoming.double()
    if not bool(go.count_nonzero()):
        raise ValueError("Singleton requires nonzero incoming gradient")
    ds_bound = 4 * gamma(q.shape[-1]) * (go.abs()*expanded_v.abs()).sum(-1)
    ds_bound = ds_bound.transpose(1, 2).unsqueeze(-1)
    dq_bound = ds_bound * k.repeat_interleave(groups, 1).double().abs()
    dk_bound = (ds_bound * q.double().abs()).reshape(1, k.shape[1], groups, 1, q.shape[-1]).sum(2)
    dv = go.reshape(1, 1, k.shape[1], groups, q.shape[-1]).sum(3).transpose(1, 2).to(v.dtype)
    return expanded_v.to(v.dtype), dv, dq_bound, dk_bound


def semantic_incoming(length, heads, dimension, *, sparse=False):
    """Independent nonzero dense or tail-sparse represented BF16 fixture."""
    values = torch.arange(length*heads*dimension).reshape(1, length, heads, dimension)
    go = ((values % 11 - 5).float()/8).to(torch.bfloat16)
    if sparse:
        go[:, :max(0, length-3)] = 0
    if not bool(go.count_nonzero()):
        raise ValueError("Semantic fixture must be nonzero")
    return go


def operation_errors(torch_module, actual, reference, component, *, oracle=False):
    """Fresh v3 gate with unchanged original diagnostics and oracle sanity.

API mirrors large_sft_attention_probe.errors(torch, actual, reference,
component, oracle=False). Ordinary operation pass uses ideal FP32-reference
norm and max excess after subtracting its nearest-BF16 representability error.
Oracle=True preserves original FP32-to-FP64 sanity gates without subtraction.
"""
    try:
        from .large_sft_attention_probe import errors
    except ImportError:
        from large_sft_attention_probe import errors
    report = errors(torch_module, actual, reference, component, oracle=oracle)
    report['policy_version'] = 'v3_predeclared_representation_excess'
    report['original_policy_passed'] = report['passed']
    if oracle:
        return report
    x, y = actual.double(), reference.double()
    floor = (reference.to(torch_module.bfloat16).double() - y).abs()
    excess = ((x-y).abs()-floor).clamp_min(0)
    rms = y.square().mean().sqrt()
    if float(rms):
        maximum = float(excess.max()/rms)
    else:
        maximum = 0. if not bool(excess.any()) else float('inf')
    report['max_representation_excess_over_RMS'] = maximum
    report['representation_floor_max_absolute'] = float(floor.max())
    report['passed'] = report['finite'] and report['relative_L2'] <= NORM_LIMITS[component] and maximum <= .25
    return report
