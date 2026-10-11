"""Default-off resident frozen MLP chunk checkpoints to enable the 32K baseline."""
from contextlib import contextmanager


def create(torch, original, *, enabled=False):
    if not enabled:
        raise ValueError('Explicit baseline memory-fit binding required')
    from torch.utils.checkpoint import checkpoint

    def forward(module, inputs):
        if (inputs.ndim != 3 or inputs.shape[0] != 1
                or not 0 < inputs.shape[1] <= 32768
                or inputs.dtype != torch.bfloat16 or not inputs.is_cuda
                or any(p.requires_grad for p in module.parameters())):
            raise ValueError('Frozen resident BF16 single-document MLP only')
        return torch.cat([
            checkpoint(lambda part: original(module, part), part, use_reentrant=False)
            for part in inputs.split(1024, dim=1)
        ], dim=1)
    return forward


@contextmanager
def binding(torch, native, *, enabled=False):
    original = native.Gemma4TextMLP.forward
    replacement = create(torch, original, enabled=enabled)
    native.Gemma4TextMLP.forward = replacement
    try:
        yield
    finally:
        if native.Gemma4TextMLP.forward is not replacement:
            raise ValueError('Owned MLP binding changed')
        native.Gemma4TextMLP.forward = original


if __name__ == '__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
