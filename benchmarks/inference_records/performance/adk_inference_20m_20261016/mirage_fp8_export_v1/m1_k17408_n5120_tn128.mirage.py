import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_11(dtensor10000119: tl.tensor, dtensor10000115: tl.tensor, dtensor10000116: tl.tensor, dtensor10000117: tl.tensor, dtensor10000118: tl.tensor):
  stensor20000383 = tl.zeros((16,128,), dtype=tl.float32)
  # Original shape: (1,128,)
  for i in range(136):
    stensor20000376 = tl.load(dtensor10000115 + (tl.arange(0, 16))[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 1))
    stensor20000377 = tl.load(dtensor10000116 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 17408, mask=None)
    stensor20000378 = tl.load(dtensor10000117 + (tl.arange(0, 1))[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=None)
    stensor20000379 = tl.load(dtensor10000118 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 136, mask=None)
    stensor20000380 = tl.dot(stensor20000376, stensor20000377)
    stensor20000381 = stensor20000380 * stensor20000378
    stensor20000382 = stensor20000381 * stensor20000379
    stensor20000383 += stensor20000382
  tl.store(dtensor10000119 + (tl.arange(0, 16))[:, None] * 5120 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000383, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000115, dtensor10000116, dtensor10000117, dtensor10000118, dtensor10000119):
  device = torch.device('cuda')
  custom_kernel_11[(40, 1, 1)](dtensor10000119, dtensor10000115, dtensor10000116, dtensor10000117, dtensor10000118)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000115 = torch.randn((1,17408,), dtype=torch.float16).to(device=device)
  dtensor10000116 = torch.randn((17408,5120,), dtype=torch.float16).to(device=device)
  dtensor10000117 = torch.randn((1,136,), dtype=torch.float16).to(device=device)
  dtensor10000118 = torch.randn((136,40,), dtype=torch.float16).to(device=device)
  dtensor10000119 = torch.zeros((1,5120,), dtype=torch.float16).to(device=device)
  custom_kernel_11[(40, 1, 1)](dtensor10000119, dtensor10000115, dtensor10000116, dtensor10000117, dtensor10000118)
