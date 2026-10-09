"""BF16 operands/FP32 output with FP32 frozen-head hidden-state VJP.

No trainable-head gradient support. The caller must disable TF32/reduced
precision and qualify this arithmetic change; serving forward only is shared.
"""
import torch


class FrozenHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, weight):
        if weight.requires_grad or states.dtype!=torch.bfloat16 or weight.dtype!=torch.bfloat16:
            raise ValueError('Only represented BF16 states and a frozen BF16 head supported')
        ctx.save_for_backward(weight)
        return torch.mm(states,weight.t(),out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, incoming):
        (weight,)=ctx.saved_tensors
        # Preserve FP32 incoming derivative until the whole dot product ends.
        gradient=incoming.float().matmul(weight.float()).to(torch.bfloat16)
        return gradient,None


def project(states,weight):return FrozenHead.apply(states,weight)
