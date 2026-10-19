"""Test native BF16/FP32 GEMM epilogue addition for high/residual products.

The first output is privately owned. Add the second GEMM into it with beta1;
full native product bytes must match before any model integration.
"""


def product(torch,high,low,value):
    assert high.dtype == low.dtype == value.dtype == torch.bfloat16
    assert high.shape == low.shape and high.ndim == value.ndim in (2,3)
    mm,add = (torch.mm,torch.addmm) if high.ndim == 2 else (torch.bmm,torch.baddbmm)
    result = mm(high,value,out_dtype=torch.float32)
    return add(result,low,value,beta=1,alpha=1,out_dtype=torch.float32,out=result)
