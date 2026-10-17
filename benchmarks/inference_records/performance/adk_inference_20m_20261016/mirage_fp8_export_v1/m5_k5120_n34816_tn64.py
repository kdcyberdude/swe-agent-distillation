import triton
import triton.language as tl
@triton.jit
def custom_kernel_4(dtensor10000049: tl.tensor, dtensor10000045: tl.tensor, dtensor10000046: tl.tensor, dtensor10000047: tl.tensor, dtensor10000048: tl.tensor):
  stensor20000159 = tl.zeros((16,64,), dtype=tl.float32)
  # Original shape: (5,64,)
  for i in range(40):
    stensor20000152 = tl.load(dtensor10000045 + (tl.arange(0, 16))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 5))
    stensor20000153 = tl.load(dtensor10000046 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :] * 5120, mask=None)
    stensor20000154 = tl.load(dtensor10000047 + (tl.arange(0, 16))[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 5))
    stensor20000155 = tl.load(dtensor10000048 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 40, mask=None)
    stensor20000156 = tl.dot(stensor20000152, stensor20000153)
    stensor20000157 = stensor20000156 * stensor20000154
    stensor20000158 = stensor20000157 * stensor20000155
    stensor20000159 += stensor20000158
  tl.store(dtensor10000049 + (tl.arange(0, 16))[:, None] * 34816 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :], stensor20000159, mask=((tl.arange(0, 16)[:, None]) < 5))
