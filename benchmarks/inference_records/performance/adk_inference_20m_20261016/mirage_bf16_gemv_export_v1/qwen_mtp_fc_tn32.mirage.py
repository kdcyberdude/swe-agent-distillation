import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_8(dtensor10000053: tl.tensor, dtensor10000051: tl.tensor, dtensor10000052: tl.tensor):
  stensor20000143 = tl.zeros((16,32,), dtype=tl.float32)
  # Original shape: (1,32,)
  for i in range(80):
    stensor20000140 = tl.load(dtensor10000051 + (tl.arange(0, 1))[:, None] * 10240 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000141 = tl.load(dtensor10000052 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :] * 10240, mask=None)
    stensor20000142 = tl.sum(tl.trans(stensor20000141.to(tl.float32)) * stensor20000140.to(tl.float32), axis=1)[None, :]
    stensor20000143 += stensor20000142
  tl.store(dtensor10000053 + (tl.arange(0, 16))[:, None] * 5120 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :], stensor20000143, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000051, dtensor10000052, dtensor10000053):
  device = torch.device('cuda')
  custom_kernel_8[(160, 1, 1)](dtensor10000053, dtensor10000051, dtensor10000052)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000051 = torch.randn((1,10240,), dtype=torch.float16).to(device=device)
  dtensor10000052 = torch.randn((10240,5120,), dtype=torch.float16).to(device=device)
  dtensor10000053 = torch.zeros((1,5120,), dtype=torch.float16).to(device=device)
  custom_kernel_8[(160, 1, 1)](dtensor10000053, dtensor10000051, dtensor10000052)
