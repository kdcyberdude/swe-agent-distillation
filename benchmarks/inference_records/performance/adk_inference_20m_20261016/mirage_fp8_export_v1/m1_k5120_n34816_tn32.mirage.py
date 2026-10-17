import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_0(dtensor10000009: tl.tensor, dtensor10000005: tl.tensor, dtensor10000006: tl.tensor, dtensor10000007: tl.tensor, dtensor10000008: tl.tensor):
  stensor20000031 = tl.zeros((16,32,), dtype=tl.float32)
  # Original shape: (1,32,)
  for i in range(40):
    stensor20000024 = tl.load(dtensor10000005 + (tl.arange(0, 16))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 1))
    stensor20000025 = tl.load(dtensor10000006 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :] * 5120, mask=None)
    stensor20000026 = tl.load(dtensor10000007 + (tl.arange(0, 1))[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=None)
    stensor20000027 = tl.load(dtensor10000008 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 40, mask=None)
    stensor20000028 = tl.dot(stensor20000024, stensor20000025)
    stensor20000029 = stensor20000028 * stensor20000026
    stensor20000030 = stensor20000029 * stensor20000027
    stensor20000031 += stensor20000030
  tl.store(dtensor10000009 + (tl.arange(0, 16))[:, None] * 34816 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :], stensor20000031, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000005, dtensor10000006, dtensor10000007, dtensor10000008, dtensor10000009):
  device = torch.device('cuda')
  custom_kernel_0[(1088, 1, 1)](dtensor10000009, dtensor10000005, dtensor10000006, dtensor10000007, dtensor10000008)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000005 = torch.randn((1,5120,), dtype=torch.float16).to(device=device)
  dtensor10000006 = torch.randn((5120,34816,), dtype=torch.float16).to(device=device)
  dtensor10000007 = torch.randn((1,40,), dtype=torch.float16).to(device=device)
  dtensor10000008 = torch.randn((40,1088,), dtype=torch.float16).to(device=device)
  dtensor10000009 = torch.zeros((1,34816,), dtype=torch.float16).to(device=device)
  custom_kernel_0[(1088, 1, 1)](dtensor10000009, dtensor10000005, dtensor10000006, dtensor10000007, dtensor10000008)
