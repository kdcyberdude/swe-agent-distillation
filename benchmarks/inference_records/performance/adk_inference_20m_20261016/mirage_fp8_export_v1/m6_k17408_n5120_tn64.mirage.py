import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_16(dtensor10000169: tl.tensor, dtensor10000165: tl.tensor, dtensor10000166: tl.tensor, dtensor10000167: tl.tensor, dtensor10000168: tl.tensor):
  stensor20000543 = tl.zeros((16,64,), dtype=tl.float32)
  # Original shape: (6,64,)
  for i in range(136):
    stensor20000536 = tl.load(dtensor10000165 + (tl.arange(0, 16))[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 6))
    stensor20000537 = tl.load(dtensor10000166 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :] * 17408, mask=None)
    stensor20000538 = tl.load(dtensor10000167 + (tl.arange(0, 16))[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 6))
    stensor20000539 = tl.load(dtensor10000168 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 136, mask=None)
    stensor20000540 = tl.dot(stensor20000536, stensor20000537)
    stensor20000541 = stensor20000540 * stensor20000538
    stensor20000542 = stensor20000541 * stensor20000539
    stensor20000543 += stensor20000542
  tl.store(dtensor10000169 + (tl.arange(0, 16))[:, None] * 5120 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :], stensor20000543, mask=((tl.arange(0, 16)[:, None]) < 6))


def execute_mugraph(dtensor10000165, dtensor10000166, dtensor10000167, dtensor10000168, dtensor10000169):
  device = torch.device('cuda')
  custom_kernel_16[(80, 1, 1)](dtensor10000169, dtensor10000165, dtensor10000166, dtensor10000167, dtensor10000168)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000165 = torch.randn((6,17408,), dtype=torch.float16).to(device=device)
  dtensor10000166 = torch.randn((17408,5120,), dtype=torch.float16).to(device=device)
  dtensor10000167 = torch.randn((6,136,), dtype=torch.float16).to(device=device)
  dtensor10000168 = torch.randn((136,80,), dtype=torch.float16).to(device=device)
  dtensor10000169 = torch.zeros((6,5120,), dtype=torch.float16).to(device=device)
  custom_kernel_16[(80, 1, 1)](dtensor10000169, dtensor10000165, dtensor10000166, dtensor10000167, dtensor10000168)
