import triton
import triton.language as tl
@triton.jit
def custom_kernel_0(dtensor10000005: tl.tensor, dtensor10000003: tl.tensor, dtensor10000004: tl.tensor):
  stensor20000015 = tl.zeros((16,16,), dtype=tl.float32)
  # Original shape: (1,8,)
  for i in range(42):
    stensor20000012 = tl.load(dtensor10000003 + (tl.arange(0, 1))[:, None] * 5376 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000013 = tl.load(dtensor10000004 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 8 + tl.arange(0, 16))[None, :] * 5376, mask=((tl.arange(0, 16)[None, :]) < 8))
    stensor20000014 = tl.sum(tl.trans(stensor20000013.to(tl.float32)) * stensor20000012.to(tl.float32), axis=1)[None, :]
    stensor20000015 += stensor20000014
  tl.store(dtensor10000005 + (tl.arange(0, 16))[:, None] * 32768 + (tl.program_id(0) * 8 + tl.arange(0, 16))[None, :], stensor20000015, mask=(((tl.arange(0, 16)[:, None]) < 1)&((tl.arange(0, 16)[None, :]) < 8)))
