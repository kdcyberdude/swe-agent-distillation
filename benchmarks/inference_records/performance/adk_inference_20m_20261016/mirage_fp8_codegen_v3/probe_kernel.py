import triton
import triton.language as tl
@triton.jit
def custom_kernel_0(dtensor10000009: tl.tensor, dtensor10000005: tl.tensor, dtensor10000006: tl.tensor, dtensor10000007: tl.tensor, dtensor10000008: tl.tensor):
  stensor20000031 = tl.zeros((16,128,), dtype=tl.float32)
  # Original shape: (5,128,)
  for i in range(2):
    stensor20000024 = tl.load(dtensor10000005 + (tl.arange(0, 16))[:, None] * 256 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 5))
    stensor20000025 = tl.load(dtensor10000006 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 256, mask=None)
    stensor20000026 = tl.load(dtensor10000007 + (tl.arange(0, 16))[:, None] * 2 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 5))
    stensor20000027 = tl.load(dtensor10000008 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 2, mask=None)
    stensor20000028 = tl.dot(stensor20000024, stensor20000025)
    stensor20000029 = stensor20000028 * stensor20000026
    stensor20000030 = stensor20000029 * stensor20000027
    stensor20000031 += stensor20000030
  tl.store(dtensor10000009 + (tl.arange(0, 16))[:, None] * 256 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000031, mask=((tl.arange(0, 16)[:, None]) < 5))
