import triton
import triton.language as tl
@triton.jit
def custom_kernel_10(dtensor10000109: tl.tensor, dtensor10000105: tl.tensor, dtensor10000106: tl.tensor, dtensor10000107: tl.tensor, dtensor10000108: tl.tensor):
  stensor20000351 = tl.zeros((16,64,), dtype=tl.float32)
  # Original shape: (1,64,)
  for i in range(136):
    stensor20000344 = tl.load(dtensor10000105 + (tl.arange(0, 16))[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 1))
    stensor20000345 = tl.load(dtensor10000106 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :] * 17408, mask=None)
    stensor20000346 = tl.load(dtensor10000107 + (tl.arange(0, 1))[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=None)
    stensor20000347 = tl.load(dtensor10000108 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 136, mask=None)
    stensor20000348 = tl.dot(stensor20000344, stensor20000345)
    stensor20000349 = stensor20000348 * stensor20000346
    stensor20000350 = stensor20000349 * stensor20000347
    stensor20000351 += stensor20000350
  tl.store(dtensor10000109 + (tl.arange(0, 16))[:, None] * 5120 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :], stensor20000351, mask=((tl.arange(0, 16)[:, None]) < 1))
