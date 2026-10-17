import triton
import triton.language as tl
import triton.ops as ops
import torch
import sys
import os
sys.path.append(os.environ['KERNELS_PATH'])
from triton_kernels import *

@triton.jit
def custom_kernel_9(dtensor10000099: tl.tensor, dtensor10000095: tl.tensor, dtensor10000096: tl.tensor, dtensor10000097: tl.tensor, dtensor10000098: tl.tensor):
  stensor20000319 = tl.zeros((16,32,), dtype=tl.float32)
  # Original shape: (1,32,)
  for i in range(136):
    stensor20000312 = tl.load(dtensor10000095 + (tl.arange(0, 16))[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 1))
    stensor20000313 = tl.load(dtensor10000096 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :] * 17408, mask=None)
    stensor20000314 = tl.load(dtensor10000097 + (tl.arange(0, 1))[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=None)
    stensor20000315 = tl.load(dtensor10000098 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 136, mask=None)
    stensor20000316 = tl.dot(stensor20000312, stensor20000313)
    stensor20000317 = stensor20000316 * stensor20000314
    stensor20000318 = stensor20000317 * stensor20000315
    stensor20000319 += stensor20000318
  tl.store(dtensor10000099 + (tl.arange(0, 16))[:, None] * 5120 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :], stensor20000319, mask=((tl.arange(0, 16)[:, None]) < 1))


def execute_mugraph(dtensor10000095, dtensor10000096, dtensor10000097, dtensor10000098, dtensor10000099):
  device = torch.device('cuda')
  custom_kernel_9[(160, 1, 1)](dtensor10000099, dtensor10000095, dtensor10000096, dtensor10000097, dtensor10000098)

if __name__ == "__main__":
  device = torch.device('cuda')
  dtensor10000095 = torch.randn((1,17408,), dtype=torch.float16).to(device=device)
  dtensor10000096 = torch.randn((17408,5120,), dtype=torch.float16).to(device=device)
  dtensor10000097 = torch.randn((1,136,), dtype=torch.float16).to(device=device)
  dtensor10000098 = torch.randn((136,160,), dtype=torch.float16).to(device=device)
  dtensor10000099 = torch.zeros((1,5120,), dtype=torch.float16).to(device=device)
  custom_kernel_9[(160, 1, 1)](dtensor10000099, dtensor10000095, dtensor10000096, dtensor10000097, dtensor10000098)
