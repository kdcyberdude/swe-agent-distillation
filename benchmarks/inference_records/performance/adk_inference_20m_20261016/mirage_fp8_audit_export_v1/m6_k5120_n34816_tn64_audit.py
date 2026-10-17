import triton
import triton.language as tl

@triton.jit
def custom_kernel_7(dtensor10000079: tl.tensor, dtensor10000075: tl.tensor, dtensor10000076: tl.tensor, dtensor10000077: tl.tensor, dtensor10000078: tl.tensor, mirage_hits: tl.tensor, mirage_last_a: tl.tensor, mirage_last_scale: tl.tensor):
    if tl.program_id(0) == 0:
        tl.atomic_add(mirage_hits, 1, sem='relaxed')
    stensor20000255 = tl.zeros((16, 64), dtype=tl.float32)
    for i in range(40):
        stensor20000248 = tl.load(dtensor10000075 + tl.arange(0, 16)[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 6)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_a + tl.arange(0, 16)[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, stensor20000248, mask=tl.arange(0, 16)[:, None] < 6)
        stensor20000249 = tl.load(dtensor10000076 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :] * 5120, mask=None)
        stensor20000250 = tl.load(dtensor10000077 + tl.arange(0, 16)[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 6)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_scale + tl.arange(0, 16)[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, stensor20000250, mask=tl.arange(0, 16)[:, None] < 6)
        stensor20000251 = tl.load(dtensor10000078 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 40, mask=None)
        stensor20000252 = tl.dot(stensor20000248, stensor20000249)
        stensor20000253 = stensor20000252 * stensor20000250
        stensor20000254 = stensor20000253 * stensor20000251
        stensor20000255 += stensor20000254
    tl.store(dtensor10000079 + tl.arange(0, 16)[:, None] * 34816 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :], stensor20000255, mask=tl.arange(0, 16)[:, None] < 6)
