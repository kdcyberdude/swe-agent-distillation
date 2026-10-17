import triton
import triton.language as tl
@triton.jit
def custom_kernel_12(dtensor10000077: tl.tensor, dtensor10000075: tl.tensor, dtensor10000076: tl.tensor):
  stensor20000207 = tl.zeros((16,16,), dtype=tl.float32)
  # Original shape: (1,8,)
  for i in range(40):
    stensor20000204 = tl.load(dtensor10000075 + (tl.arange(0, 1))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000205 = tl.load(dtensor10000076 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 8 + tl.arange(0, 16))[None, :] * 5120, mask=((tl.arange(0, 16)[None, :]) < 8))
    stensor20000206 = tl.sum(tl.trans(stensor20000205.to(tl.float32)) * stensor20000204.to(tl.float32), axis=1)[None, :]
    stensor20000207 += stensor20000206
  tl.store(dtensor10000077 + (tl.arange(0, 16))[:, None] * 24832 + (tl.program_id(0) * 8 + tl.arange(0, 16))[None, :], stensor20000207, mask=(((tl.arange(0, 16)[:, None]) < 1)&((tl.arange(0, 16)[None, :]) < 8)))
