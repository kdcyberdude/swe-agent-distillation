import triton
import triton.language as tl

@triton.jit
def custom_kernel_14(dtensor10000149: tl.tensor, dtensor10000145: tl.tensor, dtensor10000146: tl.tensor, dtensor10000147: tl.tensor, dtensor10000148: tl.tensor, mirage_hits: tl.tensor, mirage_last_a: tl.tensor, mirage_last_scale: tl.tensor):
    if tl.program_id(0) == 0:
        tl.atomic_add(mirage_hits, 1, sem='relaxed')
    stensor20000479 = tl.zeros((16, 128), dtype=tl.float32)
    for i in range(136):
        stensor20000472 = tl.load(dtensor10000145 + tl.arange(0, 16)[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 5)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_a + tl.arange(0, 16)[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, stensor20000472, mask=tl.arange(0, 16)[:, None] < 5)
        stensor20000473 = tl.load(dtensor10000146 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :] * 17408, mask=None)
        stensor20000474 = tl.load(dtensor10000147 + tl.arange(0, 16)[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 5)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_scale + tl.arange(0, 16)[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, stensor20000474, mask=tl.arange(0, 16)[:, None] < 5)
        stensor20000475 = tl.load(dtensor10000148 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 136, mask=None)
        stensor20000476 = tl.dot(stensor20000472, stensor20000473)
        stensor20000477 = stensor20000476 * stensor20000474
        stensor20000478 = stensor20000477 * stensor20000475
        stensor20000479 += stensor20000478
    tl.store(dtensor10000149 + tl.arange(0, 16)[:, None] * 5120 + (tl.program_id(0) * 128 + tl.arange(0, 128))[None, :], stensor20000479, mask=tl.arange(0, 16)[:, None] < 5)
