"""Default-off native W4 projection and genuine original BF16 LoRA screen.

Torch, original checkpoint tensors and the exact native callable come from an
admitted caller. This source imports no framework, opens no model and launches
nothing. Full policies should use the existing grouped RawOwner, rather than
retain one dense represented weight for every projection.
"""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def packed_guard(torch, packed, scales, shape, max_dense_bytes):
    n, k = shape
    require(type(n) is int and type(k) is int and n > 0 and n % 128 == 0
            and k > 0 and k % 32 == 0, 'Original group32 projection shape')
    require(isinstance(packed, torch.Tensor) and isinstance(scales, torch.Tensor)
            and packed.device.type == 'cuda' and packed.device == scales.device
            and packed.dtype == torch.int32 and scales.dtype == torch.bfloat16
            and tuple(packed.shape) == (n, k // 8)
            and tuple(scales.shape) == (n, k // 32)
            and packed.is_contiguous() and scales.is_contiguous()
            and not packed.requires_grad and not scales.requires_grad,
            'Original immutable CT I32 packing and BF16 group32 scales on CUDA')
    require(type(max_dense_bytes) is int and 0 < max_dense_bytes <= 512 * 2**20
            and n * k * 2 <= max_dense_bytes, 'Bounded temporary represented weight')


def represented_weight(torch, packed, scales, shape, *, max_dense_bytes=512 * 2**20):
    """Generalize the proven original Q inverse without changing its arithmetic.

    Original CT nibble order is unpacked before BF16 scale multiplication. This
    is not an inverse of Marlin's prepared storage. The entire decoded weight
    exists only inside one VJP, or one explicitly admitted operation screen.
    """
    packed_guard(torch, packed, scales, shape, max_dense_bytes)
    n, k = shape
    weight = torch.empty(shape, dtype=torch.bfloat16, device=packed.device)
    for start in range(0, n, 128):
        block = packed[start:start + 128]
        unpacked = torch.empty((128, k), dtype=torch.int8, device=packed.device)
        for nibble in range(8):
            unpacked[:, nibble::8] = ((block >> (4 * nibble)) & 15) - 8
        weight[start:start + 128] = (
            unpacked.reshape(128, k // 32, 32).to(torch.bfloat16)
            * scales[start:start + 128, :, None]).reshape(128, k)
    return weight


def build(torch, native_forward, packed, scales, shape, *, max_rows=32768,
          max_dense_bytes=512 * 2**20, enabled=False):
    """Projection operation only; original native forward remains the value.

    The caller proves that native_forward's packed state represents exactly
    packed/scales and the selected output slice. No forward row splitting,
    output conversion, score substitution or derivative proxy is introduced.
    """
    require(enabled is True, 'Default-off original-weight native projection')
    require(callable(native_forward) and type(max_rows) is int and 0 < max_rows <= 32768,
            'Exact native callable and combined32768 row bound')
    shape = tuple(shape)
    packed_guard(torch, packed, scales, shape, max_dense_bytes)
    versions = (packed._version, scales._version)

    class PackedFrozenBase(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs):
            packed_guard(torch, packed, scales, shape, max_dense_bytes)
            require((packed._version, scales._version) == versions,
                    'Original packed/scales mutated')
            require(inputs.device == packed.device and inputs.dtype == torch.bfloat16
                    and inputs.ndim >= 2 and inputs.shape[-1] == shape[1]
                    and 0 < inputs.numel() // shape[1] <= max_rows,
                    'Original BF16 CUDA input within combined32768 rows')
            ctx.stream = torch.cuda.current_stream(inputs.device).cuda_stream
            value = native_forward(inputs)
            require(value.device == inputs.device and value.dtype == inputs.dtype
                    and tuple(value.shape) == (*inputs.shape[:-1], shape[0]),
                    'Native selected projection output geometry')
            return value

        @staticmethod
        def backward(ctx, incoming):
            if not ctx.needs_input_grad[0]:
                return None
            require((packed._version, scales._version) == versions
                    and torch.cuda.current_stream(packed.device).cuda_stream == ctx.stream,
                    'Original immutable packed state and admitted stream lifetime')
            require(incoming.device == packed.device and incoming.dtype == torch.bfloat16
                    and incoming.shape[-1] == shape[0]
                    and 0 < incoming.numel() // shape[0] <= max_rows,
                    'Original BF16 incoming gradient geometry')
            require(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False,
                    'Original FP32 accumulation reduction control')
            weight = represented_weight(torch, packed, scales, shape,
                                        max_dense_bytes=max_dense_bytes)
            gradient = incoming.reshape(-1, shape[0]).matmul(weight)
            del weight
            return gradient.reshape(*incoming.shape[:-1], shape[1])

    return PackedFrozenBase.apply


def lora_screen(torch, native_projection, original_lora_forward, inputs, a, b, incoming,
                *, enabled=False):
    """Execute genuine autograd for the unchanged original q/v LoRA formula.

    Returns CUDA values/gradients for the caller's declared FP32 reference checks.
    No optimizer or full-policy/cycle qualification follows from this operation.
    Include both B=0 and nonzero B fixtures: first-step dA=0 is expected at B=0.
    """
    require(enabled is True, 'Default-off native projection plus original LoRA screen')
    require(callable(native_projection) and callable(original_lora_forward), 'Original callable pair')
    require(inputs.device.type == 'cuda' and inputs.dtype == torch.bfloat16
            and a.device == b.device == incoming.device == inputs.device
            and a.dtype == b.dtype == incoming.dtype == torch.bfloat16
            and tuple(a.shape) == (32, inputs.shape[-1])
            and b.ndim == 2 and b.shape[1] == 32
            and tuple(incoming.shape) == (*inputs.shape[:-1], b.shape[0])
            and not any(x.requires_grad for x in (inputs, a, b, incoming)),
            'Original frozen operands, BF16 rank32/alpha64 and exact incoming geometry')

    class Base(torch.nn.Module):
        def forward(self, x):
            return native_projection(x)

    class LoRA(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base_layer = Base()
            self.lora_A = torch.nn.Linear(a.shape[1], 32, bias=False,
                                          device='meta', dtype=a.dtype)
            self.lora_B = torch.nn.Linear(32, b.shape[0], bias=False,
                                          device='meta', dtype=b.dtype)
            self.lora_A.weight = torch.nn.Parameter(a.clone())
            self.lora_B.weight = torch.nn.Parameter(b.clone())
            self.scaling = 2.0

        def forward(self, x):
            return original_lora_forward(self, x)

    module = LoRA()
    x = inputs.clone().requires_grad_(True)
    output = module(x)
    torch.autograd.backward(output, incoming)
    require(x.grad is not None and module.lora_A.weight.grad is not None
            and module.lora_B.weight.grad is not None, 'Genuine dX, dA and dB required')
    return dict(output=output, dX=x.grad, dA=module.lora_A.weight.grad,
                dB=module.lora_B.weight.grad, module=module,
                native_projection_only=True, optimizer_steps=0,
                full_policy_qualified=False, cycle_qualified=False)


if __name__ == '__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"optimizer_steps":0}')
