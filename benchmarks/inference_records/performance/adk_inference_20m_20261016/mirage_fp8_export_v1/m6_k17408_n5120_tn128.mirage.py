import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_17(dtensor10000179: tl.tensor, dtensor10000175: tl.tensor, dtensor10000176: tl.tensor, dtensor10000177: tl.tensor, dtensor10000178: tl.tensor):
  stensor20000575 = tl.zeros((16,128,), dtype=tl.float32)
  # Original shape: (6,128,)
  for i in range(136):
    stensor20000568 = tl.load(dtensor10000175 + (tl.arange(0, 16))[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 6))
    stensor20000569 = tl.load(dtensor10000176 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 17408, mask=None)
    stensor20000570 = tl.load(dtensor10000177 + (tl.arange(0, 16))[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 6))
    stensor20000571 = tl.load(dtensor10000178 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 136, mask=None)
    stensor20000572 = tl.dot(stensor20000568, stensor20000569)
    stensor20000573 = stensor20000572 * stensor20000570
    stensor20000574 = stensor20000573 * stensor20000571
    stensor20000575 += stensor20000574
  tl.store(dtensor10000179 + (tl.arange(0, 16))[:, None] * 5120 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000575, mask=((tl.arange(0, 16)[:, None]) < 6))


def execute_mugraph(dtensor10000175, dtensor10000176, dtensor10000177, dtensor10000178, dtensor10000179):
  device = torch.device('cuda')
  custom_kernel_17[(40, 1, 1)](dtensor10000179, dtensor10000175, dtensor10000176, dtensor10000177, dtensor10000178)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000175 = torch.randn((6,17408,), dtype=torch.float16).to(device=device)
  dtensor10000176 = torch.randn((17408,5120,), dtype=torch.float16).to(device=device)
  dtensor10000177 = torch.randn((6,136,), dtype=torch.float16).to(device=device)
  dtensor10000178 = torch.randn((136,40,), dtype=torch.float16).to(device=device)
  dtensor10000179 = torch.zeros((6,5120,), dtype=torch.float16).to(device=device)
  custom_kernel_17[(40, 1, 1)](dtensor10000179, dtensor10000175, dtensor10000176, dtensor10000177, dtensor10000178)
