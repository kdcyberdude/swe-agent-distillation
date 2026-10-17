import triton
import triton.language as tl
@triton.jit
def custom_kernel_15(dtensor10000095: tl.tensor, dtensor10000093: tl.tensor, dtensor10000094: tl.tensor):
  stensor20000255 = tl.zeros((16,64,), dtype=tl.float32)
  # Original shape: (1,64,)
  for i in range(40):
    stensor20000252 = tl.load(dtensor10000093 + (tl.arange(0, 1))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000253 = tl.load(dtensor10000094 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :] * 5120, mask=None)
    stensor20000254 = tl.sum(tl.trans(stensor20000253.to(tl.float32)) * stensor20000252.to(tl.float32), axis=1)[None, :]
    stensor20000255 += stensor20000254
  tl.store(dtensor10000095 + (tl.arange(0, 16))[:, None] * 24832 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :], stensor20000255, mask=((tl.arange(0, 16)[:, None]) < 1))
