import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_1(dtensor10000019: tl.tensor, dtensor10000015: tl.tensor, dtensor10000016: tl.tensor, dtensor10000017: tl.tensor, dtensor10000018: tl.tensor):
  stensor20000063 = tl.zeros((16,64,), dtype=tl.float32)
  # Original shape: (1,64,)
  for i in range(40):
    stensor20000056 = tl.load(dtensor10000015 + (tl.arange(0, 16))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 1))
    stensor20000057 = tl.load(dtensor10000016 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :] * 5120, mask=None)
    stensor20000058 = tl.load(dtensor10000017 + (tl.arange(0, 1))[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=None)
    stensor20000059 = tl.load(dtensor10000018 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 40, mask=None)
    stensor20000060 = tl.dot(stensor20000056, stensor20000057)
    stensor20000061 = stensor20000060 * stensor20000058
    stensor20000062 = stensor20000061 * stensor20000059
    stensor20000063 += stensor20000062
  tl.store(dtensor10000019 + (tl.arange(0, 16))[:, None] * 34816 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :], stensor20000063, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000015, dtensor10000016, dtensor10000017, dtensor10000018, dtensor10000019):
  device = torch.device('cuda')
  custom_kernel_1[(544, 1, 1)](dtensor10000019, dtensor10000015, dtensor10000016, dtensor10000017, dtensor10000018)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000015 = torch.randn((1,5120,), dtype=torch.float16).to(device=device)
  dtensor10000016 = torch.randn((5120,34816,), dtype=torch.float16).to(device=device)
  dtensor10000017 = torch.randn((1,40,), dtype=torch.float16).to(device=device)
  dtensor10000018 = torch.randn((40,544,), dtype=torch.float16).to(device=device)
  dtensor10000019 = torch.zeros((1,34816,), dtype=torch.float16).to(device=device)
  custom_kernel_1[(544, 1, 1)](dtensor10000019, dtensor10000015, dtensor10000016, dtensor10000017, dtensor10000018)
