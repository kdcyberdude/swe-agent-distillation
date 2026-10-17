import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_16(dtensor10000101: tl.tensor, dtensor10000099: tl.tensor, dtensor10000100: tl.tensor):
  stensor20000271 = tl.zeros((16,128,), dtype=tl.float32)
  # Original shape: (1,128,)
  for i in range(40):
    stensor20000268 = tl.load(dtensor10000099 + (tl.arange(0, 1))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000269 = tl.load(dtensor10000100 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 5120, mask=None)
    stensor20000270 = tl.sum(tl.trans(stensor20000269.to(tl.float32)) * stensor20000268.to(tl.float32), axis=1)[None, :]
    stensor20000271 += stensor20000270
  tl.store(dtensor10000101 + (tl.arange(0, 16))[:, None] * 24832 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000271, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000099, dtensor10000100, dtensor10000101):
  device = torch.device('cuda')
  custom_kernel_16[(194, 1, 1)](dtensor10000101, dtensor10000099, dtensor10000100)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000099 = torch.randn((1,5120,), dtype=torch.float16).to(device=device)
  dtensor10000100 = torch.randn((5120,24832,), dtype=torch.float16).to(device=device)
  dtensor10000101 = torch.zeros((1,24832,), dtype=torch.float16).to(device=device)
  custom_kernel_16[(194, 1, 1)](dtensor10000101, dtensor10000099, dtensor10000100)
