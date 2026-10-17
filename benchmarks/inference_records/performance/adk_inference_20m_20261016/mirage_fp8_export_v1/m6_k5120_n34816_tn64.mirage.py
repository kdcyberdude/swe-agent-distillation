import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_7(dtensor10000079: tl.tensor, dtensor10000075: tl.tensor, dtensor10000076: tl.tensor, dtensor10000077: tl.tensor, dtensor10000078: tl.tensor):
  stensor20000255 = tl.zeros((16,64,), dtype=tl.float32)
  # Original shape: (6,64,)
  for i in range(40):
    stensor20000248 = tl.load(dtensor10000075 + (tl.arange(0, 16))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 6))
    stensor20000249 = tl.load(dtensor10000076 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :] * 5120, mask=None)
    stensor20000250 = tl.load(dtensor10000077 + (tl.arange(0, 16))[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 6))
    stensor20000251 = tl.load(dtensor10000078 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 40, mask=None)
    stensor20000252 = tl.dot(stensor20000248, stensor20000249)
    stensor20000253 = stensor20000252 * stensor20000250
    stensor20000254 = stensor20000253 * stensor20000251
    stensor20000255 += stensor20000254
  tl.store(dtensor10000079 + (tl.arange(0, 16))[:, None] * 34816 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :], stensor20000255, mask=((tl.arange(0, 16)[:, None]) < 6))


def execute_mugraph(dtensor10000075, dtensor10000076, dtensor10000077, dtensor10000078, dtensor10000079):
  device = torch.device('cuda')
  custom_kernel_7[(544, 1, 1)](dtensor10000079, dtensor10000075, dtensor10000076, dtensor10000077, dtensor10000078)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000075 = torch.randn((6,5120,), dtype=torch.float16).to(device=device)
  dtensor10000076 = torch.randn((5120,34816,), dtype=torch.float16).to(device=device)
  dtensor10000077 = torch.randn((6,40,), dtype=torch.float16).to(device=device)
  dtensor10000078 = torch.randn((40,544,), dtype=torch.float16).to(device=device)
  dtensor10000079 = torch.zeros((6,34816,), dtype=torch.float16).to(device=device)
  custom_kernel_7[(544, 1, 1)](dtensor10000079, dtensor10000075, dtensor10000076, dtensor10000077, dtensor10000078)
