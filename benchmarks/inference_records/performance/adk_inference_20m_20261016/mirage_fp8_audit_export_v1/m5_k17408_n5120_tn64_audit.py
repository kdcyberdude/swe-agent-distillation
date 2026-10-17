import triton
import triton.language as tl

@triton.jit
def custom_kernel_13(dtensor10000139: tl.tensor, dtensor10000135: tl.tensor, dtensor10000136: tl.tensor, dtensor10000137: tl.tensor, dtensor10000138: tl.tensor, mirage_hits: tl.tensor, mirage_last_a: tl.tensor, mirage_last_scale: tl.tensor):
    if tl.program_id(0) == 0:
        tl.atomic_add(mirage_hits, 1, sem='relaxed')
    stensor20000447 = tl.zeros((16, 64), dtype=tl.float32)
    for i in range(136):
        stensor20000440 = tl.load(dtensor10000135 + tl.arange(0, 16)[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 5)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_a + tl.arange(0, 16)[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, stensor20000440, mask=tl.arange(0, 16)[:, None] < 5)
        stensor20000441 = tl.load(dtensor10000136 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :] * 17408, mask=None)
        stensor20000442 = tl.load(dtensor10000137 + tl.arange(0, 16)[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 5)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_scale + tl.arange(0, 16)[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, stensor20000442, mask=tl.arange(0, 16)[:, None] < 5)
        stensor20000443 = tl.load(dtensor10000138 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 136, mask=None)
        stensor20000444 = tl.dot(stensor20000440, stensor20000441)
        stensor20000445 = stensor20000444 * stensor20000442
        stensor20000446 = stensor20000445 * stensor20000443
        stensor20000447 += stensor20000446
    tl.store(dtensor10000139 + tl.arange(0, 16)[:, None] * 5120 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :], stensor20000447, mask=tl.arange(0, 16)[:, None] < 5)
