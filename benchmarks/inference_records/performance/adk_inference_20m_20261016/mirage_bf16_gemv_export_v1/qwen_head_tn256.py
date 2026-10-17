import triton
import triton.language as tl
@triton.jit
def custom_kernel_17(dtensor10000107: tl.tensor, dtensor10000105: tl.tensor, dtensor10000106: tl.tensor):
  stensor20000287 = tl.zeros((16,256,), dtype=tl.float32)
  # Original shape: (1,256,)
  for i in range(40):
    stensor20000284 = tl.load(dtensor10000105 + (tl.arange(0, 1))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000285 = tl.load(dtensor10000106 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 256 + tl.arange(0, 256))[None, :] * 5120, mask=None)
    stensor20000286 = tl.sum(tl.trans(stensor20000285.to(tl.float32)) * stensor20000284.to(tl.float32), axis=1)[None, :]
    stensor20000287 += stensor20000286
  tl.store(dtensor10000107 + (tl.arange(0, 16))[:, None] * 24832 + (tl.program_id(0) * 256 + tl.arange(0, 256))[None, :], stensor20000287, mask=((tl.arange(0, 16)[:, None]) < 1))
