"""Component-only local-attention dK/dV; preserve per-head BF16 boundaries."""
import torch


def packed_inputs(matrix, operand, width=577):
    heads, tokens, keys = matrix.shape
    if tokens != keys or operand.shape[:2] != (heads, tokens) or width < 575:
        raise ValueError('Square local512 matrix and matching represented operand required')
    origin = torch.arange((tokens + 63) // 64, device=matrix.device) * 64
    key = origin[:, None] + torch.arange(64, device=matrix.device)
    query = origin[:, None] + torch.arange(width, device=matrix.device)
    weights = matrix[:, query.clamp_max(tokens - 1)[:, None, :], key.clamp_max(tokens - 1)[:, :, None]]
    valid = (key[:, :, None] < tokens) & (query[:, None, :] < tokens)
    weights = weights.masked_fill(~valid[None], 0)
    inputs = operand[:, query.clamp_max(tokens - 1)]
    inputs = inputs.masked_fill((query >= tokens)[None, :, :, None], 0)
    return weights, inputs


def packed_gradient(matrix, operand, *, operation):
    weights, inputs = packed_inputs(matrix, operand)
    if operation == 'dK':
        # Keep original Q.T @ dS then transpose, including head output cast.
        output = torch.matmul(inputs.transpose(-1, -2), weights.transpose(-1, -2)).transpose(-1, -2)
    elif operation == 'dV':
        output = torch.matmul(weights, inputs)
    else:
        raise ValueError('Select dK or dV')
    return output.reshape(matrix.shape[0], -1, operand.shape[-1])[:, :matrix.shape[1]]
