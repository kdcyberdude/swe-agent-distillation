import triton
import triton.language as tl

@triton.jit
def custom_kernel_16(dtensor10000169: tl.tensor, dtensor10000165: tl.tensor, dtensor10000166: tl.tensor, dtensor10000167: tl.tensor, dtensor10000168: tl.tensor, mirage_hits: tl.tensor, mirage_last_a: tl.tensor, mirage_last_scale: tl.tensor):
    if tl.program_id(0) == 0:
        tl.atomic_add(mirage_hits, 1, sem='relaxed')
    stensor20000543 = tl.zeros((16, 64), dtype=tl.float32)
    for i in range(136):
        stensor20000536 = tl.load(dtensor10000165 + tl.arange(0, 16)[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 6)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_a + tl.arange(0, 16)[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, stensor20000536, mask=tl.arange(0, 16)[:, None] < 6)
        stensor20000537 = tl.load(dtensor10000166 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :] * 17408, mask=None)
        stensor20000538 = tl.load(dtensor10000167 + tl.arange(0, 16)[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 6)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_scale + tl.arange(0, 16)[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, stensor20000538, mask=tl.arange(0, 16)[:, None] < 6)
        stensor20000539 = tl.load(dtensor10000168 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 136, mask=None)
        stensor20000540 = tl.dot(stensor20000536, stensor20000537)
        stensor20000541 = stensor20000540 * stensor20000538
        stensor20000542 = stensor20000541 * stensor20000539
        stensor20000543 += stensor20000542
    tl.store(dtensor10000169 + tl.arange(0, 16)[:, None] * 5120 + (tl.program_id(0) * 64 + tl.arange(0, 64))[None, :], stensor20000543, mask=tl.arange(0, 16)[:, None] < 6)
