import triton
import triton.language as tl
@triton.jit
def custom_kernel_8(dtensor10000089: tl.tensor, dtensor10000085: tl.tensor, dtensor10000086: tl.tensor, dtensor10000087: tl.tensor, dtensor10000088: tl.tensor):
  stensor20000287 = tl.zeros((16,128,), dtype=tl.float32)
  # Original shape: (6,128,)
  for i in range(40):
    stensor20000280 = tl.load(dtensor10000085 + (tl.arange(0, 16))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 6))
    stensor20000281 = tl.load(dtensor10000086 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 5120, mask=None)
    stensor20000282 = tl.load(dtensor10000087 + (tl.arange(0, 16))[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=((tl.arange(0, 16)[:, None]) < 6))
    stensor20000283 = tl.load(dtensor10000088 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 40, mask=None)
    stensor20000284 = tl.dot(stensor20000280, stensor20000281)
    stensor20000285 = stensor20000284 * stensor20000282
    stensor20000286 = stensor20000285 * stensor20000283
    stensor20000287 += stensor20000286
  tl.store(dtensor10000089 + (tl.arange(0, 16))[:, None] * 34816 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000287, mask=((tl.arange(0, 16)[:, None]) < 6))
