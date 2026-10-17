import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_6(dtensor10000069: tl.tensor, dtensor10000065: tl.tensor, dtensor10000066: tl.tensor, dtensor10000067: tl.tensor, dtensor10000068: tl.tensor):
  stensor20000223 = tl.zeros((16,32,), dtype=tl.float32)
  # Original shape: (6,32,)
  for i in range(40):
    stensor20000216 = tl.load(dtensor10000065 + (tl.arange(0, 16))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 6))
    stensor20000217 = tl.load(dtensor10000066 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :] * 5120, mask=None)
    stensor20000218 = tl.load(dtensor10000067 + (tl.arange(0, 16))[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 6))
    stensor20000219 = tl.load(dtensor10000068 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 40, mask=None)
    stensor20000220 = tl.dot(stensor20000216, stensor20000217)
    stensor20000221 = stensor20000220 * stensor20000218
    stensor20000222 = stensor20000221 * stensor20000219
    stensor20000223 += stensor20000222
  tl.store(dtensor10000069 + (tl.arange(0, 16))[:, None] * 34816 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :], stensor20000223, mask=((tl.arange(0, 16)[:, None]) < 6))


def execute_mugraph(dtensor10000065, dtensor10000066, dtensor10000067, dtensor10000068, dtensor10000069):
  device = torch.device('cuda')
  custom_kernel_6[(1088, 1, 1)](dtensor10000069, dtensor10000065, dtensor10000066, dtensor10000067, dtensor10000068)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000065 = torch.randn((6,5120,), dtype=torch.float16).to(device=device)
  dtensor10000066 = torch.randn((5120,34816,), dtype=torch.float16).to(device=device)
  dtensor10000067 = torch.randn((6,40,), dtype=torch.float16).to(device=device)
  dtensor10000068 = torch.randn((40,1088,), dtype=torch.float16).to(device=device)
  dtensor10000069 = torch.zeros((6,34816,), dtype=torch.float16).to(device=device)
  custom_kernel_6[(1088, 1, 1)](dtensor10000069, dtensor10000065, dtensor10000066, dtensor10000067, dtensor10000068)
