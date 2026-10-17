import triton
import triton.language as tl

@triton.jit
def custom_kernel_12(dtensor10000129: tl.tensor, dtensor10000125: tl.tensor, dtensor10000126: tl.tensor, dtensor10000127: tl.tensor, dtensor10000128: tl.tensor, mirage_hits: tl.tensor, mirage_last_a: tl.tensor, mirage_last_scale: tl.tensor):
    if tl.program_id(0) == 0:
        tl.atomic_add(mirage_hits, 1, sem='relaxed')
    stensor20000415 = tl.zeros((16, 32), dtype=tl.float32)
    for i in range(136):
        stensor20000408 = tl.load(dtensor10000125 + tl.arange(0, 16)[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 5)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_a + tl.arange(0, 16)[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, stensor20000408, mask=tl.arange(0, 16)[:, None] < 5)
        stensor20000409 = tl.load(dtensor10000126 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :] * 17408, mask=None)
        stensor20000410 = tl.load(dtensor10000127 + tl.arange(0, 16)[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 5)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_scale + tl.arange(0, 16)[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, stensor20000410, mask=tl.arange(0, 16)[:, None] < 5)
        stensor20000411 = tl.load(dtensor10000128 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 136, mask=None)
        stensor20000412 = tl.dot(stensor20000408, stensor20000409)
        stensor20000413 = stensor20000412 * stensor20000410
        stensor20000414 = stensor20000413 * stensor20000411
        stensor20000415 += stensor20000414
    tl.store(dtensor10000129 + tl.arange(0, 16)[:, None] * 5120 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :], stensor20000415, mask=tl.arange(0, 16)[:, None] < 5)
