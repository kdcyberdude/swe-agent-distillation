"""Frozen BF16 head with FP32 accumulated logits before softcap/normalization."""


def create(torch):
    class Head(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden, weight):
            if hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or weight.requires_grad:
                raise ValueError('The qualified frozen BF16 head requires represented BF16 operands')
            ctx.save_for_backward(weight)
            ctx.shape = hidden.shape
            with torch.autocast('cuda', enabled=False):
                logits = torch.mm(hidden.reshape(-1, hidden.shape[-1]), weight.t(), out_dtype=torch.float32)
            return logits.reshape(*hidden.shape[:-1], weight.shape[0])

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, incoming):
            weight, = ctx.saved_tensors
            with torch.autocast('cuda', enabled=False):
                gradient = torch.mm(incoming.reshape(-1, weight.shape[0]).to(torch.bfloat16), weight)
            return gradient.reshape(ctx.shape), None
    return Head.apply
