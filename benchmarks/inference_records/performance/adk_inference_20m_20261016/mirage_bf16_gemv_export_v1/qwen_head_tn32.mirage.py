import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_14(dtensor10000089: tl.tensor, dtensor10000087: tl.tensor, dtensor10000088: tl.tensor):
  stensor20000239 = tl.zeros((16,32,), dtype=tl.float32)
  # Original shape: (1,32,)
  for i in range(40):
    stensor20000236 = tl.load(dtensor10000087 + (tl.arange(0, 1))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000237 = tl.load(dtensor10000088 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :] * 5120, mask=None)
    stensor20000238 = tl.sum(tl.trans(stensor20000237.to(tl.float32)) * stensor20000236.to(tl.float32), axis=1)[None, :]
    stensor20000239 += stensor20000238
  tl.store(dtensor10000089 + (tl.arange(0, 16))[:, None] * 24832 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :], stensor20000239, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000087, dtensor10000088, dtensor10000089):
  device = torch.device('cuda')
  custom_kernel_14[(776, 1, 1)](dtensor10000089, dtensor10000087, dtensor10000088)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000087 = torch.randn((1,5120,), dtype=torch.float16).to(device=device)
  dtensor10000088 = torch.randn((5120,24832,), dtype=torch.float16).to(device=device)
  dtensor10000089 = torch.zeros((1,24832,), dtype=torch.float16).to(device=device)
  custom_kernel_14[(776, 1, 1)](dtensor10000089, dtensor10000087, dtensor10000088)
