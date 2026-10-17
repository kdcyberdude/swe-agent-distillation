import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_2(dtensor10000029: tl.tensor, dtensor10000025: tl.tensor, dtensor10000026: tl.tensor, dtensor10000027: tl.tensor, dtensor10000028: tl.tensor):
  stensor20000095 = tl.zeros((16,128,), dtype=tl.float32)
  # Original shape: (1,128,)
  for i in range(40):
    stensor20000088 = tl.load(dtensor10000025 + (tl.arange(0, 16))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 1))
    stensor20000089 = tl.load(dtensor10000026 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 5120, mask=None)
    stensor20000090 = tl.load(dtensor10000027 + (tl.arange(0, 1))[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=None)
    stensor20000091 = tl.load(dtensor10000028 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 40, mask=None)
    stensor20000092 = tl.dot(stensor20000088, stensor20000089)
    stensor20000093 = stensor20000092 * stensor20000090
    stensor20000094 = stensor20000093 * stensor20000091
    stensor20000095 += stensor20000094
  tl.store(dtensor10000029 + (tl.arange(0, 16))[:, None] * 34816 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000095, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000025, dtensor10000026, dtensor10000027, dtensor10000028, dtensor10000029):
  device = torch.device('cuda')
  custom_kernel_2[(272, 1, 1)](dtensor10000029, dtensor10000025, dtensor10000026, dtensor10000027, dtensor10000028)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000025 = torch.randn((1,5120,), dtype=torch.float16).to(device=device)
  dtensor10000026 = torch.randn((5120,34816,), dtype=torch.float16).to(device=device)
  dtensor10000027 = torch.randn((1,40,), dtype=torch.float16).to(device=device)
  dtensor10000028 = torch.randn((40,272,), dtype=torch.float16).to(device=device)
  dtensor10000029 = torch.zeros((1,34816,), dtype=torch.float16).to(device=device)
  custom_kernel_2[(272, 1, 1)](dtensor10000029, dtensor10000025, dtensor10000026, dtensor10000027, dtensor10000028)
