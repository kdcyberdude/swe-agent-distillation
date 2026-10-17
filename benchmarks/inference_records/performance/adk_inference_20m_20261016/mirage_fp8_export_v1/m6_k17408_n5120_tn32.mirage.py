import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_15(dtensor10000159: tl.tensor, dtensor10000155: tl.tensor, dtensor10000156: tl.tensor, dtensor10000157: tl.tensor, dtensor10000158: tl.tensor):
  stensor20000511 = tl.zeros((16,32,), dtype=tl.float32)
  # Original shape: (6,32,)
  for i in range(136):
    stensor20000504 = tl.load(dtensor10000155 + (tl.arange(0, 16))[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 6))
    stensor20000505 = tl.load(dtensor10000156 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :] * 17408, mask=None)
    stensor20000506 = tl.load(dtensor10000157 + (tl.arange(0, 16))[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 6))
    stensor20000507 = tl.load(dtensor10000158 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 136, mask=None)
    stensor20000508 = tl.dot(stensor20000504, stensor20000505)
    stensor20000509 = stensor20000508 * stensor20000506
    stensor20000510 = stensor20000509 * stensor20000507
    stensor20000511 += stensor20000510
  tl.store(dtensor10000159 + (tl.arange(0, 16))[:, None] * 5120 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :], stensor20000511, mask=((tl.arange(0, 16)[:, None]) < 6))


def execute_mugraph(dtensor10000155, dtensor10000156, dtensor10000157, dtensor10000158, dtensor10000159):
  device = torch.device('cuda')
  custom_kernel_15[(160, 1, 1)](dtensor10000159, dtensor10000155, dtensor10000156, dtensor10000157, dtensor10000158)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000155 = torch.randn((6,17408,), dtype=torch.float16).to(device=device)
  dtensor10000156 = torch.randn((17408,5120,), dtype=torch.float16).to(device=device)
  dtensor10000157 = torch.randn((6,136,), dtype=torch.float16).to(device=device)
  dtensor10000158 = torch.randn((136,160,), dtype=torch.float16).to(device=device)
  dtensor10000159 = torch.zeros((6,5120,), dtype=torch.float16).to(device=device)
  custom_kernel_15[(160, 1, 1)](dtensor10000159, dtensor10000155, dtensor10000156, dtensor10000157, dtensor10000158)
