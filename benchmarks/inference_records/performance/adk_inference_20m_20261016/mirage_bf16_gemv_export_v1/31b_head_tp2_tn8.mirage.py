import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_0(dtensor10000005: tl.tensor, dtensor10000003: tl.tensor, dtensor10000004: tl.tensor):
  stensor20000015 = tl.zeros((16,16,), dtype=tl.float32)
  # Original shape: (1,8,)
  for i in range(42):
    stensor20000012 = tl.load(dtensor10000003 + (tl.arange(0, 1))[:, None] * 5376 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000013 = tl.load(dtensor10000004 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 8 + tl.arange(0, 16))[None, :] * 5376, mask=((tl.arange(0, 16)[None, :]) < 8))
    stensor20000014 = tl.sum(tl.trans(stensor20000013.to(tl.float32)) * stensor20000012.to(tl.float32), axis=1)[None, :]
    stensor20000015 += stensor20000014
  tl.store(dtensor10000005 + (tl.arange(0, 16))[:, None] * 32768 + (tl.program_id(0) * 8 + tl.arange(0, 16))[None, :], stensor20000015, mask=(((tl.arange(0, 16)[:, None]) < 1)&((tl.arange(0, 16)[None, :]) < 8)))


def execute_mugraph(dtensor10000003, dtensor10000004, dtensor10000005):
  device = torch.device('cuda')
  custom_kernel_0[(4096, 1, 1)](dtensor10000005, dtensor10000003, dtensor10000004)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000003 = torch.randn((1,5376,), dtype=torch.float16).to(device=device)
  dtensor10000004 = torch.randn((5376,32768,), dtype=torch.float16).to(device=device)
  dtensor10000005 = torch.zeros((1,32768,), dtype=torch.float16).to(device=device)
  custom_kernel_0[(4096, 1, 1)](dtensor10000005, dtensor10000003, dtensor10000004)
