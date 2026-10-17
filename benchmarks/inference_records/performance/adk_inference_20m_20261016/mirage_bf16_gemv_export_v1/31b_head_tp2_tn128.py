import triton
import triton.language as tl
@triton.jit
def custom_kernel_4(dtensor10000029: tl.tensor, dtensor10000027: tl.tensor, dtensor10000028: tl.tensor):
  stensor20000079 = tl.zeros((16,128,), dtype=tl.float32)
  # Original shape: (1,128,)
  for i in range(42):
    stensor20000076 = tl.load(dtensor10000027 + (tl.arange(0, 1))[:, None] * 5376 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000077 = tl.load(dtensor10000028 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 5376, mask=None)
    stensor20000078 = tl.sum(tl.trans(stensor20000077.to(tl.float32)) * stensor20000076.to(tl.float32), axis=1)[None, :]
    stensor20000079 += stensor20000078
  tl.store(dtensor10000029 + (tl.arange(0, 16))[:, None] * 32768 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000079, mask=((tl.arange(0, 16)[:, None]) < 1))
