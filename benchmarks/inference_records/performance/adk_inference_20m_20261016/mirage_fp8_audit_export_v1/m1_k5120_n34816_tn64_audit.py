import triton
import triton.language as tl

@triton.jit
def custom_kernel_1(dtensor10000019: tl.tensor, dtensor10000015: tl.tensor, dtensor10000016: tl.tensor, dtensor10000017: tl.tensor, dtensor10000018: tl.tensor, mirage_hits: tl.tensor, mirage_last_a: tl.tensor, mirage_last_scale: tl.tensor):
    if tl.program_id(0) == 0:
        tl.atomic_add(mirage_hits, 1, sem='relaxed')
    stensor20000063 = tl.zeros((16, 64), dtype=tl.float32)
    for i in range(40):
        stensor20000056 = tl.load(dtensor10000015 + tl.arange(0, 16)[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 1)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_a + tl.arange(0, 16)[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, stensor20000056, mask=tl.arange(0, 16)[:, None] < 1)
        stensor20000057 = tl.load(dtensor10000016 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :] * 5120, mask=None)
        stensor20000058 = tl.load(dtensor10000017 + tl.arange(0, 1)[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=None)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_scale + tl.arange(0, 1)[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, stensor20000058, mask=None)
        stensor20000059 = tl.load(dtensor10000018 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 40, mask=None)
        stensor20000060 = tl.dot(stensor20000056, stensor20000057)
        stensor20000061 = stensor20000060 * stensor20000058
        stensor20000062 = stensor20000061 * stensor20000059
        stensor20000063 += stensor20000062
    tl.store(dtensor10000019 + tl.arange(0, 16)[:, None] * 34816 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :], stensor20000063, mask=tl.arange(0, 16)[:, None] < 1)
