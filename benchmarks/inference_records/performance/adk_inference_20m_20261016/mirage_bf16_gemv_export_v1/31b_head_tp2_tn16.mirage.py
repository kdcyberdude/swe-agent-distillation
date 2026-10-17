import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_1(dtensor10000011: tl.tensor, dtensor10000009: tl.tensor, dtensor10000010: tl.tensor):
  stensor20000031 = tl.zeros((16,16,), dtype=tl.float32)
  # Original shape: (1,16,)
  for i in range(42):
    stensor20000028 = tl.load(dtensor10000009 + (tl.arange(0, 1))[:, None] * 5376 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000029 = tl.load(dtensor10000010 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 16 + tl.arange(0, 16))[None, :] * 5376, mask=None)
    stensor20000030 = tl.sum(tl.trans(stensor20000029.to(tl.float32)) * stensor20000028.to(tl.float32), axis=1)[None, :]
    stensor20000031 += stensor20000030
  tl.store(dtensor10000011 + (tl.arange(0, 16))[:, None] * 32768 + (tl.program_id(0) * 16 + tl.arange(0, 16))[None, :], stensor20000031, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000009, dtensor10000010, dtensor10000011):
  device = torch.device('cuda')
  custom_kernel_1[(2048, 1, 1)](dtensor10000011, dtensor10000009, dtensor10000010)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000009 = torch.randn((1,5376,), dtype=torch.float16).to(device=device)
  dtensor10000010 = torch.randn((5376,32768,), dtype=torch.float16).to(device=device)
  dtensor10000011 = torch.zeros((1,32768,), dtype=torch.float16).to(device=device)
  custom_kernel_1[(2048, 1, 1)](dtensor10000011, dtensor10000009, dtensor10000010)
