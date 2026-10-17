import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_14(dtensor10000149: tl.tensor, dtensor10000145: tl.tensor, dtensor10000146: tl.tensor, dtensor10000147: tl.tensor, dtensor10000148: tl.tensor):
  stensor20000479 = tl.zeros((16,128,), dtype=tl.float32)
  # Original shape: (5,128,)
  for i in range(136):
    stensor20000472 = tl.load(dtensor10000145 + (tl.arange(0, 16))[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 5))
    stensor20000473 = tl.load(dtensor10000146 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 17408, mask=None)
    stensor20000474 = tl.load(dtensor10000147 + (tl.arange(0, 16))[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 5))
    stensor20000475 = tl.load(dtensor10000148 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 136, mask=None)
    stensor20000476 = tl.dot(stensor20000472, stensor20000473)
    stensor20000477 = stensor20000476 * stensor20000474
    stensor20000478 = stensor20000477 * stensor20000475
    stensor20000479 += stensor20000478
  tl.store(dtensor10000149 + (tl.arange(0, 16))[:, None] * 5120 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000479, mask=((tl.arange(0, 16)[:, None]) < 5))


def execute_mugraph(dtensor10000145, dtensor10000146, dtensor10000147, dtensor10000148, dtensor10000149):
  device = torch.device('cuda')
  custom_kernel_14[(40, 1, 1)](dtensor10000149, dtensor10000145, dtensor10000146, dtensor10000147, dtensor10000148)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000145 = torch.randn((5,17408,), dtype=torch.float16).to(device=device)
  dtensor10000146 = torch.randn((17408,5120,), dtype=torch.float16).to(device=device)
  dtensor10000147 = torch.randn((5,136,), dtype=torch.float16).to(device=device)
  dtensor10000148 = torch.randn((136,40,), dtype=torch.float16).to(device=device)
  dtensor10000149 = torch.zeros((5,5120,), dtype=torch.float16).to(device=device)
  custom_kernel_14[(40, 1, 1)](dtensor10000149, dtensor10000145, dtensor10000146, dtensor10000147, dtensor10000148)
