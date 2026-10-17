import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_2(dtensor10000017: tl.tensor, dtensor10000015: tl.tensor, dtensor10000016: tl.tensor):
  stensor20000047 = tl.zeros((16,32,), dtype=tl.float32)
  # Original shape: (1,32,)
  for i in range(42):
    stensor20000044 = tl.load(dtensor10000015 + (tl.arange(0, 1))[:, None] * 5376 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000045 = tl.load(dtensor10000016 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :] * 5376, mask=None)
    stensor20000046 = tl.sum(tl.trans(stensor20000045.to(tl.float32)) * stensor20000044.to(tl.float32), axis=1)[None, :]
    stensor20000047 += stensor20000046
  tl.store(dtensor10000017 + (tl.arange(0, 16))[:, None] * 32768 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :], stensor20000047, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000015, dtensor10000016, dtensor10000017):
  device = torch.device('cuda')
  custom_kernel_2[(1024, 1, 1)](dtensor10000017, dtensor10000015, dtensor10000016)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000015 = torch.randn((1,5376,), dtype=torch.float16).to(device=device)
  dtensor10000016 = torch.randn((5376,32768,), dtype=torch.float16).to(device=device)
  dtensor10000017 = torch.zeros((1,32768,), dtype=torch.float16).to(device=device)
  custom_kernel_2[(1024, 1, 1)](dtensor10000017, dtensor10000015, dtensor10000016)
