import triton
import triton.language as tl
@triton.jit
def custom_kernel_3(dtensor10000023: tl.tensor, dtensor10000021: tl.tensor, dtensor10000022: tl.tensor):
  stensor20000063 = tl.zeros((16,64,), dtype=tl.float32)
  # Original shape: (1,64,)
  for i in range(42):
    stensor20000060 = tl.load(dtensor10000021 + (tl.arange(0, 1))[:, None] * 5376 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000061 = tl.load(dtensor10000022 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :] * 5376, mask=None)
    stensor20000062 = tl.sum(tl.trans(stensor20000061.to(tl.float32)) * stensor20000060.to(tl.float32), axis=1)[None, :]
    stensor20000063 += stensor20000062
  tl.store(dtensor10000023 + (tl.arange(0, 16))[:, None] * 32768 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :], stensor20000063, mask=((tl.arange(0, 16)[:, None]) < 1))
