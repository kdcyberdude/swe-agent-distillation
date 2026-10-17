import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_4(dtensor10000049: tl.tensor, dtensor10000045: tl.tensor, dtensor10000046: tl.tensor, dtensor10000047: tl.tensor, dtensor10000048: tl.tensor):
  stensor20000159 = tl.zeros((16,64,), dtype=tl.float32)
  # Original shape: (5,64,)
  for i in range(40):
    stensor20000152 = tl.load(dtensor10000045 + (tl.arange(0, 16))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 5))
    stensor20000153 = tl.load(dtensor10000046 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :] * 5120, mask=None)
    stensor20000154 = tl.load(dtensor10000047 + (tl.arange(0, 16))[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 5))
    stensor20000155 = tl.load(dtensor10000048 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 40, mask=None)
    stensor20000156 = tl.dot(stensor20000152, stensor20000153)
    stensor20000157 = stensor20000156 * stensor20000154
    stensor20000158 = stensor20000157 * stensor20000155
    stensor20000159 += stensor20000158
  tl.store(dtensor10000049 + (tl.arange(0, 16))[:, None] * 34816 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :], stensor20000159, mask=((tl.arange(0, 16)[:, None]) < 5))


def execute_mugraph(dtensor10000045, dtensor10000046, dtensor10000047, dtensor10000048, dtensor10000049):
  device = torch.device('cuda')
  custom_kernel_4[(544, 1, 1)](dtensor10000049, dtensor10000045, dtensor10000046, dtensor10000047, dtensor10000048)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000045 = torch.randn((5,5120,), dtype=torch.float16).to(device=device)
  dtensor10000046 = torch.randn((5120,34816,), dtype=torch.float16).to(device=device)
  dtensor10000047 = torch.randn((5,40,), dtype=torch.float16).to(device=device)
  dtensor10000048 = torch.randn((40,544,), dtype=torch.float16).to(device=device)
  dtensor10000049 = torch.zeros((5,34816,), dtype=torch.float16).to(device=device)
  custom_kernel_4[(544, 1, 1)](dtensor10000049, dtensor10000045, dtensor10000046, dtensor10000047, dtensor10000048)
