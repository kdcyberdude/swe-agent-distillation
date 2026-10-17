import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_7(dtensor10000047: tl.tensor, dtensor10000045: tl.tensor, dtensor10000046: tl.tensor):
  stensor20000127 = tl.zeros((16,16,), dtype=tl.float32)
  # Original shape: (1,16,)
  for i in range(80):
    stensor20000124 = tl.load(dtensor10000045 + (tl.arange(0, 1))[:, None] * 10240 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000125 = tl.load(dtensor10000046 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 16 + tl.arange(0, 16))[None, :] * 10240, mask=None)
    stensor20000126 = tl.sum(tl.trans(stensor20000125.to(tl.float32)) * stensor20000124.to(tl.float32), axis=1)[None, :]
    stensor20000127 += stensor20000126
  tl.store(dtensor10000047 + (tl.arange(0, 16))[:, None] * 5120 + (tl.program_id(0) * 16 + tl.arange(0, 16))[None, :], stensor20000127, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000045, dtensor10000046, dtensor10000047):
  device = torch.device('cuda')
  custom_kernel_7[(320, 1, 1)](dtensor10000047, dtensor10000045, dtensor10000046)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000045 = torch.randn((1,10240,), dtype=torch.float16).to(device=device)
  dtensor10000046 = torch.randn((10240,5120,), dtype=torch.float16).to(device=device)
  dtensor10000047 = torch.zeros((1,5120,), dtype=torch.float16).to(device=device)
  custom_kernel_7[(320, 1, 1)](dtensor10000047, dtensor10000045, dtensor10000046)
