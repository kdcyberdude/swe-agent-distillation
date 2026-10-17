import triton
import triton.language as tl

@triton.jit
def custom_kernel_17(dtensor10000179: tl.tensor, dtensor10000175: tl.tensor, dtensor10000176: tl.tensor, dtensor10000177: tl.tensor, dtensor10000178: tl.tensor, mirage_hits: tl.tensor, mirage_last_a: tl.tensor, mirage_last_scale: tl.tensor):
    if tl.program_id(0) == 0:
        tl.atomic_add(mirage_hits, 1, sem='relaxed')
    stensor20000575 = tl.zeros((16, 128), dtype=tl.float32)
    for i in range(136):
        stensor20000568 = tl.load(dtensor10000175 + tl.arange(0, 16)[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 6)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_a + tl.arange(0, 16)[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, stensor20000568, mask=tl.arange(0, 16)[:, None] < 6)
        stensor20000569 = tl.load(dtensor10000176 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 17408, mask=None)
        stensor20000570 = tl.load(dtensor10000177 + tl.arange(0, 16)[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 6)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_scale + tl.arange(0, 16)[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, stensor20000570, mask=tl.arange(0, 16)[:, None] < 6)
        stensor20000571 = tl.load(dtensor10000178 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 136, mask=None)
        stensor20000572 = tl.dot(stensor20000568, stensor20000569)
        stensor20000573 = stensor20000572 * stensor20000570
        stensor20000574 = stensor20000573 * stensor20000571
        stensor20000575 += stensor20000574
    tl.store(dtensor10000179 + tl.arange(0, 16)[:, None] * 5120 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000575, mask=tl.arange(0, 16)[:, None] < 6)
