import triton
import triton.language as tl
@triton.jit
def custom_kernel_13(dtensor10000083: tl.tensor, dtensor10000081: tl.tensor, dtensor10000082: tl.tensor):
  stensor20000223 = tl.zeros((16,16,), dtype=tl.float32)
  # Original shape: (1,16,)
  for i in range(40):
    stensor20000220 = tl.load(dtensor10000081 + (tl.arange(0, 1))[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=None)
    stensor20000221 = tl.load(dtensor10000082 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 16 + tl.arange(0, 16))[None, :] * 5120, mask=None)
    stensor20000222 = tl.sum(tl.trans(stensor20000221.to(tl.float32)) * stensor20000220.to(tl.float32), axis=1)[None, :]
    stensor20000223 += stensor20000222
  tl.store(dtensor10000083 + (tl.arange(0, 16))[:, None] * 24832 + (tl.program_id(0) * 16 + tl.arange(0, 16))[None, :], stensor20000223, mask=((tl.arange(0, 16)[:, None]) < 1))
