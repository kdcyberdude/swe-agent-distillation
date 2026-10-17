import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_12(dtensor10000129: tl.tensor, dtensor10000125: tl.tensor, dtensor10000126: tl.tensor, dtensor10000127: tl.tensor, dtensor10000128: tl.tensor):
  stensor20000415 = tl.zeros((16,32,), dtype=tl.float32)
  # Original shape: (5,32,)
  for i in range(136):
    stensor20000408 = tl.load(dtensor10000125 + (tl.arange(0, 16))[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 5))
    stensor20000409 = tl.load(dtensor10000126 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :] * 17408, mask=None)
    stensor20000410 = tl.load(dtensor10000127 + (tl.arange(0, 16))[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 5))
    stensor20000411 = tl.load(dtensor10000128 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 136, mask=None)
    stensor20000412 = tl.dot(stensor20000408, stensor20000409)
    stensor20000413 = stensor20000412 * stensor20000410
    stensor20000414 = stensor20000413 * stensor20000411
    stensor20000415 += stensor20000414
  tl.store(dtensor10000129 + (tl.arange(0, 16))[:, None] * 5120 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :], stensor20000415, mask=((tl.arange(0, 16)[:, None]) < 5))


def execute_mugraph(dtensor10000125, dtensor10000126, dtensor10000127, dtensor10000128, dtensor10000129):
  device = torch.device('cuda')
  custom_kernel_12[(160, 1, 1)](dtensor10000129, dtensor10000125, dtensor10000126, dtensor10000127, dtensor10000128)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000125 = torch.randn((5,17408,), dtype=torch.float16).to(device=device)
  dtensor10000126 = torch.randn((17408,5120,), dtype=torch.float16).to(device=device)
  dtensor10000127 = torch.randn((5,136,), dtype=torch.float16).to(device=device)
  dtensor10000128 = torch.randn((136,160,), dtype=torch.float16).to(device=device)
  dtensor10000129 = torch.zeros((5,5120,), dtype=torch.float16).to(device=device)
  custom_kernel_12[(160, 1, 1)](dtensor10000129, dtensor10000125, dtensor10000126, dtensor10000127, dtensor10000128)
