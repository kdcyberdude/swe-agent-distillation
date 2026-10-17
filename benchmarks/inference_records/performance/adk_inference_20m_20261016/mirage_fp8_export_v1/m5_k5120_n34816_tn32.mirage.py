import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_3(dtensor10000039: tl.tensor, dtensor10000035: tl.tensor, dtensor10000036: tl.tensor, dtensor10000037: tl.tensor, dtensor10000038: tl.tensor):
  stensor20000127 = tl.zeros((16,32,), dtype=tl.float32)
  # Original shape: (5,32,)
  for i in range(40):
    stensor20000120 = tl.load(dtensor10000035 + (tl.arange(0, 16))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 5))
    stensor20000121 = tl.load(dtensor10000036 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :] * 5120, mask=None)
    stensor20000122 = tl.load(dtensor10000037 + (tl.arange(0, 16))[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 5))
    stensor20000123 = tl.load(dtensor10000038 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 40, mask=None)
    stensor20000124 = tl.dot(stensor20000120, stensor20000121)
    stensor20000125 = stensor20000124 * stensor20000122
    stensor20000126 = stensor20000125 * stensor20000123
    stensor20000127 += stensor20000126
  tl.store(dtensor10000039 + (tl.arange(0, 16))[:, None] * 34816 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :], stensor20000127, mask=((tl.arange(0, 16)[:, None]) < 5))


def execute_mugraph(dtensor10000035, dtensor10000036, dtensor10000037, dtensor10000038, dtensor10000039):
  device = torch.device('cuda')
  custom_kernel_3[(1088, 1, 1)](dtensor10000039, dtensor10000035, dtensor10000036, dtensor10000037, dtensor10000038)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000035 = torch.randn((5,5120,), dtype=torch.float16).to(device=device)
  dtensor10000036 = torch.randn((5120,34816,), dtype=torch.float16).to(device=device)
  dtensor10000037 = torch.randn((5,40,), dtype=torch.float16).to(device=device)
  dtensor10000038 = torch.randn((40,1088,), dtype=torch.float16).to(device=device)
  dtensor10000039 = torch.zeros((5,34816,), dtype=torch.float16).to(device=device)
  custom_kernel_3[(1088, 1, 1)](dtensor10000039, dtensor10000035, dtensor10000036, dtensor10000037, dtensor10000038)
