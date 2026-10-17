import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_9(dtensor10000059: tl.tensor, dtensor10000057: tl.tensor, dtensor10000058: tl.tensor):
  stensor20000159 = tl.zeros((16,64,), dtype=tl.float32)
  # Original shape: (1,64,)
  for i in range(80):
    stensor20000156 = tl.load(dtensor10000057 + (tl.arange(0, 1))[:, None] * 10240 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000157 = tl.load(dtensor10000058 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :] * 10240, mask=None)
    stensor20000158 = tl.sum(tl.trans(stensor20000157.to(tl.float32)) * stensor20000156.to(tl.float32), axis=1)[None, :]
    stensor20000159 += stensor20000158
  tl.store(dtensor10000059 + (tl.arange(0, 16))[:, None] * 5120 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :], stensor20000159, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000057, dtensor10000058, dtensor10000059):
  device = torch.device('cuda')
  custom_kernel_9[(80, 1, 1)](dtensor10000059, dtensor10000057, dtensor10000058)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000057 = torch.randn((1,10240,), dtype=torch.float16).to(device=device)
  dtensor10000058 = torch.randn((10240,5120,), dtype=torch.float16).to(device=device)
  dtensor10000059 = torch.zeros((1,5120,), dtype=torch.float16).to(device=device)
  custom_kernel_9[(80, 1, 1)](dtensor10000059, dtensor10000057, dtensor10000058)
