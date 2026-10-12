"""Default-off operation: unchanged native W4 forward, resident BF16 weight VJP.

No framework import at module load. Root supplies Torch and a source-pinned
native forward already bound to the represented W4 weight. This module neither
decodes Marlin storage nor claims native finite-precision derivative equality.
"""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def weight_guard(torch, weight, *, max_dense_bytes):
    require(isinstance(weight, torch.Tensor) and weight.device.type == 'cuda'
            and weight.dtype == torch.bfloat16 and weight.ndim == 2
            and min(weight.shape) > 0 and weight.is_contiguous()
            and not weight.requires_grad, 'Frozen contiguous CUDA BF16 represented weight required')
    require(type(max_dense_bytes) is int and 0 < max_dense_bytes <= 512 * 2**20
            and weight.numel() * weight.element_size() <= max_dense_bytes,
            'Explicit bounded represented-weight allocation')


def input_vjp(torch, grad_output, weight, *, max_rows, max_dense_bytes):
    """For Y=X W.T, return BF16(G W); no dW for a frozen base."""
    weight_guard(torch, weight, max_dense_bytes=max_dense_bytes)
    require(isinstance(grad_output, torch.Tensor) and grad_output.device == weight.device
            and grad_output.dtype == torch.bfloat16 and grad_output.ndim >= 2
            and grad_output.shape[-1] == weight.shape[0], 'Same-device BF16 incoming gradient')
    require(type(max_rows) is int and 0 < max_rows <= 1024
            and 0 < grad_output.numel() // weight.shape[0] <= max_rows,
            'Bounded original projection rows')
    require(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False,
            'Original FP32 accumulation reduction control required')
    return grad_output.reshape(-1, weight.shape[0]).matmul(weight).reshape(
        *grad_output.shape[:-1], weight.shape[1])


def build(torch, native_forward, *, max_rows=1024, max_dense_bytes=512 * 2**20):
    """Create an unwired autograd operation; source/policy authority is external.

    native_forward(inputs) must use the original packed W4/scale tensors and
    original native Marlin call with unchanged fused projection/output slice.
    Dense weight is its independently verified represented output slice [N,K].
    Caller owns packed tensors, workspace and dense storage until backward ends.
    Only this single projection is covered; no attention, LoRA or model patch.
    """
    require(callable(native_forward), 'Source-pinned native callable required')

    class ResidentFrozenBase(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs, weight):
            weight_guard(torch, weight, max_dense_bytes=max_dense_bytes)
            require(isinstance(inputs, torch.Tensor) and inputs.device == weight.device
                    and inputs.dtype == torch.bfloat16 and inputs.ndim >= 2
                    and inputs.shape[-1] == weight.shape[1], 'Same-device original BF16 inputs')
            rows = inputs.numel() // weight.shape[1]
            require(type(max_rows) is int and 0 < max_rows <= 1024 and 0 < rows <= max_rows,
                    'Bounded original native rows')
            # Keep an owning GPU reference, deliberately outside saved-tensor
            # hooks: no implicit CPU activation-storage hook can move this W.
            ctx.weight = weight
            ctx.weight_version = weight._version
            ctx.stream = torch.cuda.current_stream(weight.device).cuda_stream
            result = native_forward(inputs)
            require(result.device == inputs.device and result.dtype == inputs.dtype
                    and tuple(result.shape) == (*inputs.shape[:-1], weight.shape[0]),
                    'Exact native output geometry and dtype')
            return result  # No detach/add/sub surrogate and no output conversion.

        @staticmethod
        def backward(ctx, grad_output):
            weight = ctx.weight
            require(weight._version == ctx.weight_version, 'Resident represented weight mutated')
            require(torch.cuda.current_stream(weight.device).cuda_stream == ctx.stream,
                    'Single admitted compute-stream lifetime required')
            if not ctx.needs_input_grad[0]:
                return None, None
            gradient = input_vjp(torch, grad_output, weight, max_rows=max_rows,
                                 max_dense_bytes=max_dense_bytes)
            return gradient, None

    return ResidentFrozenBase.apply


if __name__ == '__main__':
    print('DEFAULT_OFF: GPU-resident frozen linear operation; numerical/runtime admission required')
