import triton
import triton.language as tl
@triton.jit
def custom_kernel_2(dtensor10000029: tl.tensor, dtensor10000025: tl.tensor, dtensor10000026: tl.tensor, dtensor10000027: tl.tensor, dtensor10000028: tl.tensor):
  stensor20000095 = tl.zeros((16,128,), dtype=tl.float32)
  # Original shape: (1,128,)
  for i in range(40):
    stensor20000088 = tl.load(dtensor10000025 + (tl.arange(0, 16))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 1))
    stensor20000089 = tl.load(dtensor10000026 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 5120, mask=None)
    stensor20000090 = tl.load(dtensor10000027 + (tl.arange(0, 1))[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=None)
    stensor20000091 = tl.load(dtensor10000028 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 40, mask=None)
    stensor20000092 = tl.dot(stensor20000088, stensor20000089)
    stensor20000093 = stensor20000092 * stensor20000090
    stensor20000094 = stensor20000093 * stensor20000091
    stensor20000095 += stensor20000094
  tl.store(dtensor10000029 + (tl.arange(0, 16))[:, None] * 34816 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000095, mask=((tl.arange(0, 16)[:, None]) < 1))
