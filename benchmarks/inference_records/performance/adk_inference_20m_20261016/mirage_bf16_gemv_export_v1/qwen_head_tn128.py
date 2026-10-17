import triton
import triton.language as tl
@triton.jit
def custom_kernel_16(dtensor10000101: tl.tensor, dtensor10000099: tl.tensor, dtensor10000100: tl.tensor):
  stensor20000271 = tl.zeros((16,128,), dtype=tl.float32)
  # Original shape: (1,128,)
  for i in range(40):
    stensor20000268 = tl.load(dtensor10000099 + (tl.arange(0, 1))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000269 = tl.load(dtensor10000100 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 5120, mask=None)
    stensor20000270 = tl.sum(tl.trans(stensor20000269.to(tl.float32)) * stensor20000268.to(tl.float32), axis=1)[None, :]
    stensor20000271 += stensor20000270
  tl.store(dtensor10000101 + (tl.arange(0, 16))[:, None] * 24832 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000271, mask=((tl.arange(0, 16)[:, None]) < 1))
