import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_4(dtensor10000029: tl.tensor, dtensor10000027: tl.tensor, dtensor10000028: tl.tensor):
  stensor20000079 = tl.zeros((16,128,), dtype=tl.float32)
  # Original shape: (1,128,)
  for i in range(42):
    stensor20000076 = tl.load(dtensor10000027 + (tl.arange(0, 1))[:, None] * 5376 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000077 = tl.load(dtensor10000028 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 5376, mask=None)
    stensor20000078 = tl.sum(tl.trans(stensor20000077.to(tl.float32)) * stensor20000076.to(tl.float32), axis=1)[None, :]
    stensor20000079 += stensor20000078
  tl.store(dtensor10000029 + (tl.arange(0, 16))[:, None] * 32768 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000079, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000027, dtensor10000028, dtensor10000029):
  device = torch.device('cuda')
  custom_kernel_4[(256, 1, 1)](dtensor10000029, dtensor10000027, dtensor10000028)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000027 = torch.randn((1,5376,), dtype=torch.float16).to(device=device)
  dtensor10000028 = torch.randn((5376,32768,), dtype=torch.float16).to(device=device)
  dtensor10000029 = torch.zeros((1,32768,), dtype=torch.float16).to(device=device)
  custom_kernel_4[(256, 1, 1)](dtensor10000029, dtensor10000027, dtensor10000028)
