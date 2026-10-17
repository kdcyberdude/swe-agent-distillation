import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_5(dtensor10000059: tl.tensor, dtensor10000055: tl.tensor, dtensor10000056: tl.tensor, dtensor10000057: tl.tensor, dtensor10000058: tl.tensor):
  stensor20000191 = tl.zeros((16,128,), dtype=tl.float32)
  # Original shape: (5,128,)
  for i in range(40):
    stensor20000184 = tl.load(dtensor10000055 + (tl.arange(0, 16))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 5))
    stensor20000185 = tl.load(dtensor10000056 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 5120, mask=None)
    stensor20000186 = tl.load(dtensor10000057 + (tl.arange(0, 16))[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 5))
    stensor20000187 = tl.load(dtensor10000058 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 40, mask=None)
    stensor20000188 = tl.dot(stensor20000184, stensor20000185)
    stensor20000189 = stensor20000188 * stensor20000186
    stensor20000190 = stensor20000189 * stensor20000187
    stensor20000191 += stensor20000190
  tl.store(dtensor10000059 + (tl.arange(0, 16))[:, None] * 34816 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000191, mask=((tl.arange(0, 16)[:, None]) < 5))


def execute_mugraph(dtensor10000055, dtensor10000056, dtensor10000057, dtensor10000058, dtensor10000059):
  device = torch.device('cuda')
  custom_kernel_5[(272, 1, 1)](dtensor10000059, dtensor10000055, dtensor10000056, dtensor10000057, dtensor10000058)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000055 = torch.randn((5,5120,), dtype=torch.float16).to(device=device)
  dtensor10000056 = torch.randn((5120,34816,), dtype=torch.float16).to(device=device)
  dtensor10000057 = torch.randn((5,40,), dtype=torch.float16).to(device=device)
  dtensor10000058 = torch.randn((40,272,), dtype=torch.float16).to(device=device)
  dtensor10000059 = torch.zeros((5,34816,), dtype=torch.float16).to(device=device)
  custom_kernel_5[(272, 1, 1)](dtensor10000059, dtensor10000055, dtensor10000056, dtensor10000057, dtensor10000058)
