import triton
import triton.language as tl

@triton.jit
def custom_kernel_11(dtensor10000119: tl.tensor, dtensor10000115: tl.tensor, dtensor10000116: tl.tensor, dtensor10000117: tl.tensor, dtensor10000118: tl.tensor, mirage_hits: tl.tensor, mirage_last_a: tl.tensor, mirage_last_scale: tl.tensor):
    if tl.program_id(0) == 0:
        tl.atomic_add(mirage_hits, 1, sem='relaxed')
    stensor20000383 = tl.zeros((16, 128), dtype=tl.float32)
    for i in range(136):
        stensor20000376 = tl.load(dtensor10000115 + tl.arange(0, 16)[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 1)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_a + tl.arange(0, 16)[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, stensor20000376, mask=tl.arange(0, 16)[:, None] < 1)
        stensor20000377 = tl.load(dtensor10000116 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 17408, mask=None)
        stensor20000378 = tl.load(dtensor10000117 + tl.arange(0, 1)[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=None)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_scale + tl.arange(0, 1)[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, stensor20000378, mask=None)
        stensor20000379 = tl.load(dtensor10000118 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 136, mask=None)
        stensor20000380 = tl.dot(stensor20000376, stensor20000377)
        stensor20000381 = stensor20000380 * stensor20000378
        stensor20000382 = stensor20000381 * stensor20000379
        stensor20000383 += stensor20000382
    tl.store(dtensor10000119 + tl.arange(0, 16)[:, None] * 5120 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000383, mask=tl.arange(0, 16)[:, None] < 1)
