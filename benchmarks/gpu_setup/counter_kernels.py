"""Small NVTX-scoped kernels for privileged Nsight hardware-counter capture."""
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
a = torch.full((8192, 8192), 0.01, device="cuda", dtype=torch.bfloat16)
b = torch.full_like(a, 0.02)
c = torch.empty_like(a)
for _ in range(10):
    torch.mm(a, b, out=c)
torch.cuda.synchronize()
torch.cuda.nvtx.range_push("benchmark")
torch.mm(a, b, out=c)
torch.cuda.nvtx.range_pop()
torch.cuda.synchronize()
del a, b, c
source = torch.ones(256 * 1024 * 1024, device="cuda", dtype=torch.bfloat16)
target = torch.empty_like(source)
for _ in range(10):
    torch.add(source, 0, out=target)
torch.cuda.synchronize()
torch.cuda.nvtx.range_push("benchmark")
torch.add(source, 0, out=target)
torch.cuda.nvtx.range_pop()
torch.cuda.synchronize()
