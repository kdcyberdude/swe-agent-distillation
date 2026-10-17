import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_8(dtensor10000089: tl.tensor, dtensor10000085: tl.tensor, dtensor10000086: tl.tensor, dtensor10000087: tl.tensor, dtensor10000088: tl.tensor):
  stensor20000287 = tl.zeros((16,128,), dtype=tl.float32)
  # Original shape: (6,128,)
  for i in range(40):
    stensor20000280 = tl.load(dtensor10000085 + (tl.arange(0, 16))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 6))
    stensor20000281 = tl.load(dtensor10000086 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 5120, mask=None)
    stensor20000282 = tl.load(dtensor10000087 + (tl.arange(0, 16))[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 6))
    stensor20000283 = tl.load(dtensor10000088 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 40, mask=None)
    stensor20000284 = tl.dot(stensor20000280, stensor20000281)
    stensor20000285 = stensor20000284 * stensor20000282
    stensor20000286 = stensor20000285 * stensor20000283
    stensor20000287 += stensor20000286
  tl.store(dtensor10000089 + (tl.arange(0, 16))[:, None] * 34816 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000287, mask=((tl.arange(0, 16)[:, None]) < 6))


def execute_mugraph(dtensor10000085, dtensor10000086, dtensor10000087, dtensor10000088, dtensor10000089):
  device = torch.device('cuda')
  custom_kernel_8[(272, 1, 1)](dtensor10000089, dtensor10000085, dtensor10000086, dtensor10000087, dtensor10000088)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000085 = torch.randn((6,5120,), dtype=torch.float16).to(device=device)
  dtensor10000086 = torch.randn((5120,34816,), dtype=torch.float16).to(device=device)
  dtensor10000087 = torch.randn((6,40,), dtype=torch.float16).to(device=device)
  dtensor10000088 = torch.randn((40,272,), dtype=torch.float16).to(device=device)
  dtensor10000089 = torch.zeros((6,34816,), dtype=torch.float16).to(device=device)
  custom_kernel_8[(272, 1, 1)](dtensor10000089, dtensor10000085, dtensor10000086, dtensor10000087, dtensor10000088)
