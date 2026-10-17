import triton
import triton.language as tl
@triton.jit
def custom_kernel_1(dtensor10000011: tl.tensor, dtensor10000009: tl.tensor, dtensor10000010: tl.tensor):
  stensor20000031 = tl.zeros((16,16,), dtype=tl.float32)
  # Original shape: (1,16,)
  for i in range(42):
    stensor20000028 = tl.load(dtensor10000009 + (tl.arange(0, 1))[:, None] * 5376 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000029 = tl.load(dtensor10000010 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 16 + tl.arange(0, 16))[None, :] * 5376, mask=None)
    stensor20000030 = tl.sum(tl.trans(stensor20000029.to(tl.float32)) * stensor20000028.to(tl.float32), axis=1)[None, :]
    stensor20000031 += stensor20000030
  tl.store(dtensor10000011 + (tl.arange(0, 16))[:, None] * 32768 + (tl.program_id(0) * 16 + tl.arange(0, 16))[None, :], stensor20000031, mask=((tl.arange(0, 16)[:, None]) < 1))
