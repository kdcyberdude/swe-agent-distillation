import triton
import triton.language as tl
@triton.jit
def custom_kernel_6(dtensor10000041: tl.tensor, dtensor10000039: tl.tensor, dtensor10000040: tl.tensor):
  stensor20000111 = tl.zeros((16,16,), dtype=tl.float32)
  # Original shape: (1,8,)
  for i in range(80):
    stensor20000108 = tl.load(dtensor10000039 + (tl.arange(0, 1))[:, None] * 10240 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000109 = tl.load(dtensor10000040 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 8 + tl.arange(0, 16))[None, :] * 10240, mask=((tl.arange(0, 16)[None, :]) < 8))
    stensor20000110 = tl.sum(tl.trans(stensor20000109.to(tl.float32)) * stensor20000108.to(tl.float32), axis=1)[None, :]
    stensor20000111 += stensor20000110
  tl.store(dtensor10000041 + (tl.arange(0, 16))[:, None] * 5120 + (tl.program_id(0) * 8 + tl.arange(0, 16))[None, :], stensor20000111, mask=(((tl.arange(0, 16)[:, None]) < 1)&((tl.arange(0, 16)[None, :]) < 8)))
