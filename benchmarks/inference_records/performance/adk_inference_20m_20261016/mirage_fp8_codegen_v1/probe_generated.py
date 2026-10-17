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
  stensor20000031 = tl.zeros((16,128,), dtype=tl.float32)
  # Original shape: (5,128,)
  for i in range(2):
    stensor20000024 = tl.load(dtensor10000005 + (tl.arange(0, 16))[:, None] * 256 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 5))
    stensor20000025 = tl.load(dtensor10000006 + (i * 128 + tl.arange(0, 128))[:, None] * 256 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000026 = tl.load(dtensor10000007 + (tl.arange(0, 16))[:, None] * 2 + (i * 1 + tl.arange(0, 16))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 5))
    stensor20000027 = tl.load(dtensor10000008 + (i * 1 + tl.arange(0, 16))[:, None] * 2 + (tl.program_id(0) * 1 + tl.arange(0, 16))[None, :] * 1, mask=None)
    stensor20000028 = tl.dot(stensor20000024, stensor20000025)
    stensor20000029 = stensor20000028 * stensor20000026
    stensor20000030 = stensor20000029 * stensor20000027
    stensor20000031 += stensor20000030
  tl.store(dtensor10000009 + (tl.arange(0, 16))[:, None] * 256 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000031, mask=((tl.arange(0, 16)[:, None]) < 5))


def execute_mugraph(dtensor10000005, dtensor10000006, dtensor10000007, dtensor10000008, dtensor10000009):
  device = torch.device('cuda')
  custom_kernel_0[(2, 1, 1)](dtensor10000009, dtensor10000005, dtensor10000006, dtensor10000007, dtensor10000008)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000005 = torch.randn((5,256,), dtype=torch.float16).to(device=device)
  dtensor10000006 = torch.randn((256,256,), dtype=torch.float16).to(device=device)
  dtensor10000007 = torch.randn((5,2,), dtype=torch.float16).to(device=device)
  dtensor10000008 = torch.randn((2,2,), dtype=torch.float16).to(device=device)
  dtensor10000009 = torch.zeros((5,256,), dtype=torch.float16).to(device=device)
  custom_kernel_0[(2, 1, 1)](dtensor10000009, dtensor10000005, dtensor10000006, dtensor10000007, dtensor10000008)
