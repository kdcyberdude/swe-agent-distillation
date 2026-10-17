import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_10(dtensor10000065: tl.tensor, dtensor10000063: tl.tensor, dtensor10000064: tl.tensor):
  stensor20000175 = tl.zeros((16,128,), dtype=tl.float32)
  # Original shape: (1,128,)
  for i in range(80):
    stensor20000172 = tl.load(dtensor10000063 + (tl.arange(0, 1))[:, None] * 10240 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000173 = tl.load(dtensor10000064 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 10240, mask=None)
    stensor20000174 = tl.sum(tl.trans(stensor20000173.to(tl.float32)) * stensor20000172.to(tl.float32), axis=1)[None, :]
    stensor20000175 += stensor20000174
  tl.store(dtensor10000065 + (tl.arange(0, 16))[:, None] * 5120 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000175, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000063, dtensor10000064, dtensor10000065):
  device = torch.device('cuda')
  custom_kernel_10[(40, 1, 1)](dtensor10000065, dtensor10000063, dtensor10000064)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000063 = torch.randn((1,10240,), dtype=torch.float16).to(device=device)
  dtensor10000064 = torch.randn((10240,5120,), dtype=torch.float16).to(device=device)
  dtensor10000065 = torch.zeros((1,5120,), dtype=torch.float16).to(device=device)
  custom_kernel_10[(40, 1, 1)](dtensor10000065, dtensor10000063, dtensor10000064)
