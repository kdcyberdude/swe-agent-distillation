import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_11(dtensor10000071: tl.tensor, dtensor10000069: tl.tensor, dtensor10000070: tl.tensor):
  stensor20000191 = tl.zeros((16,256,), dtype=tl.float32)
  # Original shape: (1,256,)
  for i in range(80):
    stensor20000188 = tl.load(dtensor10000069 + (tl.arange(0, 1))[:, None] * 10240 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000189 = tl.load(dtensor10000070 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 256 + tl.arange(0, 256))[None, :] * 10240, mask=None)
    stensor20000190 = tl.sum(tl.trans(stensor20000189.to(tl.float32)) * stensor20000188.to(tl.float32), axis=1)[None, :]
    stensor20000191 += stensor20000190
  tl.store(dtensor10000071 + (tl.arange(0, 16))[:, None] * 5120 + (tl.program_id(0) * 256 + tl.arange(0, 256))[None, :], stensor20000191, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000069, dtensor10000070, dtensor10000071):
  device = torch.device('cuda')
  custom_kernel_11[(20, 1, 1)](dtensor10000071, dtensor10000069, dtensor10000070)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000069 = torch.randn((1,10240,), dtype=torch.float16).to(device=device)
  dtensor10000070 = torch.randn((10240,5120,), dtype=torch.float16).to(device=device)
  dtensor10000071 = torch.zeros((1,5120,), dtype=torch.float16).to(device=device)
  custom_kernel_11[(20, 1, 1)](dtensor10000071, dtensor10000069, dtensor10000070)
