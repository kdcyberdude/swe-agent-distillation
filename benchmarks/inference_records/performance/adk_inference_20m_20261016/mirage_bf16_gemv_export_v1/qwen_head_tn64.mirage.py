import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_15(dtensor10000095: tl.tensor, dtensor10000093: tl.tensor, dtensor10000094: tl.tensor):
  stensor20000255 = tl.zeros((16,64,), dtype=tl.float32)
  # Original shape: (1,64,)
  for i in range(40):
    stensor20000252 = tl.load(dtensor10000093 + (tl.arange(0, 1))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000253 = tl.load(dtensor10000094 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :] * 5120, mask=None)
    stensor20000254 = tl.sum(tl.trans(stensor20000253.to(tl.float32)) * stensor20000252.to(tl.float32), axis=1)[None, :]
    stensor20000255 += stensor20000254
  tl.store(dtensor10000095 + (tl.arange(0, 16))[:, None] * 24832 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :], stensor20000255, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000093, dtensor10000094, dtensor10000095):
  device = torch.device('cuda')
  custom_kernel_15[(388, 1, 1)](dtensor10000095, dtensor10000093, dtensor10000094)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000093 = torch.randn((1,5120,), dtype=torch.float16).to(device=device)
  dtensor10000094 = torch.randn((5120,24832,), dtype=torch.float16).to(device=device)
  dtensor10000095 = torch.zeros((1,24832,), dtype=torch.float16).to(device=device)
  custom_kernel_15[(388, 1, 1)](dtensor10000095, dtensor10000093, dtensor10000094)
