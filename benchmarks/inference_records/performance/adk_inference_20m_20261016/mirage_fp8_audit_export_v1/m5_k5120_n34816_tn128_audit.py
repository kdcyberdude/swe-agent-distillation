import triton
import triton.language as tl

@triton.jit
def custom_kernel_5(dtensor10000059: tl.tensor, dtensor10000055: tl.tensor, dtensor10000056: tl.tensor, dtensor10000057: tl.tensor, dtensor10000058: tl.tensor, mirage_hits: tl.tensor, mirage_last_a: tl.tensor, mirage_last_scale: tl.tensor):
    if tl.program_id(0) == 0:
        tl.atomic_add(mirage_hits, 1, sem='relaxed')
    stensor20000191 = tl.zeros((16, 128), dtype=tl.float32)
    for i in range(40):
        stensor20000184 = tl.load(dtensor10000055 + tl.arange(0, 16)[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 5)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_a + tl.arange(0, 16)[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, stensor20000184, mask=tl.arange(0, 16)[:, None] < 5)
        stensor20000185 = tl.load(dtensor10000056 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 5120, mask=None)
        stensor20000186 = tl.load(dtensor10000057 + tl.arange(0, 16)[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 5)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_scale + tl.arange(0, 16)[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, stensor20000186, mask=tl.arange(0, 16)[:, None] < 5)
        stensor20000187 = tl.load(dtensor10000058 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 40, mask=None)
        stensor20000188 = tl.dot(stensor20000184, stensor20000185)
        stensor20000189 = stensor20000188 * stensor20000186
        stensor20000190 = stensor20000189 * stensor20000187
        stensor20000191 += stensor20000190
    tl.store(dtensor10000059 + tl.arange(0, 16)[:, None] * 34816 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000191, mask=tl.arange(0, 16)[:, None] < 5)
