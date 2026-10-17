import triton
import triton.language as tl
@triton.jit
def custom_kernel_2(dtensor10000017: tl.tensor, dtensor10000015: tl.tensor, dtensor10000016: tl.tensor):
  stensor20000047 = tl.zeros((16,32,), dtype=tl.float32)
  # Original shape: (1,32,)
  for i in range(42):
    stensor20000044 = tl.load(dtensor10000015 + (tl.arange(0, 1))[:, None] * 5376 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000045 = tl.load(dtensor10000016 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :] * 5376, mask=None)
    stensor20000046 = tl.sum(tl.trans(stensor20000045.to(tl.float32)) * stensor20000044.to(tl.float32), axis=1)[None, :]
    stensor20000047 += stensor20000046
  tl.store(dtensor10000017 + (tl.arange(0, 16))[:, None] * 32768 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :], stensor20000047, mask=((tl.arange(0, 16)[:, None]) < 1))
