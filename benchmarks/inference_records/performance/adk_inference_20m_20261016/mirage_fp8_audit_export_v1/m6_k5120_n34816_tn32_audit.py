import triton
import triton.language as tl

@triton.jit
def custom_kernel_6(dtensor10000069: tl.tensor, dtensor10000065: tl.tensor, dtensor10000066: tl.tensor, dtensor10000067: tl.tensor, dtensor10000068: tl.tensor, mirage_hits: tl.tensor, mirage_last_a: tl.tensor, mirage_last_scale: tl.tensor):
    if tl.program_id(0) == 0:
        tl.atomic_add(mirage_hits, 1, sem='relaxed')
    stensor20000223 = tl.zeros((16, 32), dtype=tl.float32)
    for i in range(40):
        stensor20000216 = tl.load(dtensor10000065 + tl.arange(0, 16)[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 6)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_a + tl.arange(0, 16)[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, stensor20000216, mask=tl.arange(0, 16)[:, None] < 6)
        stensor20000217 = tl.load(dtensor10000066 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :] * 5120, mask=None)
        stensor20000218 = tl.load(dtensor10000067 + tl.arange(0, 16)[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 6)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_scale + tl.arange(0, 16)[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, stensor20000218, mask=tl.arange(0, 16)[:, None] < 6)
        stensor20000219 = tl.load(dtensor10000068 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 40, mask=None)
        stensor20000220 = tl.dot(stensor20000216, stensor20000217)
        stensor20000221 = stensor20000220 * stensor20000218
        stensor20000222 = stensor20000221 * stensor20000219
        stensor20000223 += stensor20000222
    tl.store(dtensor10000069 + tl.arange(0, 16)[:, None] * 34816 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :], stensor20000223, mask=tl.arange(0, 16)[:, None] < 6)
