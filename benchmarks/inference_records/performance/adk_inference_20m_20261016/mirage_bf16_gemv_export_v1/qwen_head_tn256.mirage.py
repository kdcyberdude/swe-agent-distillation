import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_17(dtensor10000107: tl.tensor, dtensor10000105: tl.tensor, dtensor10000106: tl.tensor):
  stensor20000287 = tl.zeros((16,256,), dtype=tl.float32)
  # Original shape: (1,256,)
  for i in range(40):
    stensor20000284 = tl.load(dtensor10000105 + (tl.arange(0, 1))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000285 = tl.load(dtensor10000106 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 256 + tl.arange(0, 256))[None, :] * 5120, mask=None)
    stensor20000286 = tl.sum(tl.trans(stensor20000285.to(tl.float32)) * stensor20000284.to(tl.float32), axis=1)[None, :]
    stensor20000287 += stensor20000286
  tl.store(dtensor10000107 + (tl.arange(0, 16))[:, None] * 24832 + (tl.program_id(0) * 256 + tl.arange(0, 256))[None, :], stensor20000287, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000105, dtensor10000106, dtensor10000107):
  device = torch.device('cuda')
  custom_kernel_17[(97, 1, 1)](dtensor10000107, dtensor10000105, dtensor10000106)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000105 = torch.randn((1,5120,), dtype=torch.float16).to(device=device)
  dtensor10000106 = torch.randn((5120,24832,), dtype=torch.float16).to(device=device)
  dtensor10000107 = torch.zeros((1,24832,), dtype=torch.float16).to(device=device)
  custom_kernel_17[(97, 1, 1)](dtensor10000107, dtensor10000105, dtensor10000106)
