"""Native beta1 epilogue only for the exact screened global KV-gradient shape."""
try:
    from . import large_sft_native_dual_product as epilogue
except ImportError:
    import large_sft_native_dual_product as epilogue


def selected(high,value):
    return (high.ndim == value.ndim == 3 and high.shape[0] == value.shape[0] == 1
        and high.stride(-2) == 1 and high.shape[-2] >= 12288
        and high.shape[-1] == value.shape[-2] == 2048 and value.shape[-1] == 512)


def product(torch,high,low,value):
    if selected(high,value):return epilogue.product(torch,high,low,value)
    mm = torch.mm if high.ndim == 2 else torch.bmm
    return mm(high,value,out_dtype=torch.float32)+mm(low,value,out_dtype=torch.float32)
