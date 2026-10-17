import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_5(dtensor10000035: tl.tensor, dtensor10000033: tl.tensor, dtensor10000034: tl.tensor):
  stensor20000095 = tl.zeros((16,256,), dtype=tl.float32)
  # Original shape: (1,256,)
  for i in range(42):
    stensor20000092 = tl.load(dtensor10000033 + (tl.arange(0, 1))[:, None] * 5376 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000093 = tl.load(dtensor10000034 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 256 + tl.arange(0, 256))[None, :] * 5376, mask=None)
    stensor20000094 = tl.sum(tl.trans(stensor20000093.to(tl.float32)) * stensor20000092.to(tl.float32), axis=1)[None, :]
    stensor20000095 += stensor20000094
  tl.store(dtensor10000035 + (tl.arange(0, 16))[:, None] * 32768 + (tl.program_id(0) * 256 + tl.arange(0, 256))[None, :], stensor20000095, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000033, dtensor10000034, dtensor10000035):
  device = torch.device('cuda')
  custom_kernel_5[(128, 1, 1)](dtensor10000035, dtensor10000033, dtensor10000034)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000033 = torch.randn((1,5376,), dtype=torch.float16).to(device=device)
  dtensor10000034 = torch.randn((5376,32768,), dtype=torch.float16).to(device=device)
  dtensor10000035 = torch.zeros((1,32768,), dtype=torch.float16).to(device=device)
  custom_kernel_5[(128, 1, 1)](dtensor10000035, dtensor10000033, dtensor10000034)
