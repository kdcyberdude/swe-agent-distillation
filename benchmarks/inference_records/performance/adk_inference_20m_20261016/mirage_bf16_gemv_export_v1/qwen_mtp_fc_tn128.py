import triton
import triton.language as tl
@triton.jit
def custom_kernel_10(dtensor10000065: tl.tensor, dtensor10000063: tl.tensor, dtensor10000064: tl.tensor):
  stensor20000175 = tl.zeros((16,128,), dtype=tl.float32)
  # Original shape: (1,128,)
  for i in range(80):
    stensor20000172 = tl.load(dtensor10000063 + (tl.arange(0, 1))[:, None] * 10240 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000173 = tl.load(dtensor10000064 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 10240, mask=None)
    stensor20000174 = tl.sum(tl.trans(stensor20000173.to(tl.float32)) * stensor20000172.to(tl.float32), axis=1)[None, :]
    stensor20000175 += stensor20000174
  tl.store(dtensor10000065 + (tl.arange(0, 16))[:, None] * 5120 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000175, mask=((tl.arange(0, 16)[:, None]) < 1))
