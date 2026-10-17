import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_10(dtensor10000109: tl.tensor, dtensor10000105: tl.tensor, dtensor10000106: tl.tensor, dtensor10000107: tl.tensor, dtensor10000108: tl.tensor):
  stensor20000351 = tl.zeros((16,64,), dtype=tl.float32)
  # Original shape: (1,64,)
  for i in range(136):
    stensor20000344 = tl.load(dtensor10000105 + (tl.arange(0, 16))[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 1))
    stensor20000345 = tl.load(dtensor10000106 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :] * 17408, mask=None)
    stensor20000346 = tl.load(dtensor10000107 + (tl.arange(0, 1))[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=None)
    stensor20000347 = tl.load(dtensor10000108 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 136, mask=None)
    stensor20000348 = tl.dot(stensor20000344, stensor20000345)
    stensor20000349 = stensor20000348 * stensor20000346
    stensor20000350 = stensor20000349 * stensor20000347
    stensor20000351 += stensor20000350
  tl.store(dtensor10000109 + (tl.arange(0, 16))[:, None] * 5120 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :], stensor20000351, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000105, dtensor10000106, dtensor10000107, dtensor10000108, dtensor10000109):
  device = torch.device('cuda')
  custom_kernel_10[(80, 1, 1)](dtensor10000109, dtensor10000105, dtensor10000106, dtensor10000107, dtensor10000108)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000105 = torch.randn((1,17408,), dtype=torch.float16).to(device=device)
  dtensor10000106 = torch.randn((17408,5120,), dtype=torch.float16).to(device=device)
  dtensor10000107 = torch.randn((1,136,), dtype=torch.float16).to(device=device)
  dtensor10000108 = torch.randn((136,80,), dtype=torch.float16).to(device=device)
  dtensor10000109 = torch.zeros((1,5120,), dtype=torch.float16).to(device=device)
  custom_kernel_10[(80, 1, 1)](dtensor10000109, dtensor10000105, dtensor10000106, dtensor10000107, dtensor10000108)
