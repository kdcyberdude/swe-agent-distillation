import triton
import triton.language as tl

@triton.jit
def custom_kernel_15(dtensor10000159: tl.tensor, dtensor10000155: tl.tensor, dtensor10000156: tl.tensor, dtensor10000157: tl.tensor, dtensor10000158: tl.tensor, mirage_hits: tl.tensor, mirage_last_a: tl.tensor, mirage_last_scale: tl.tensor):
    if tl.program_id(0) == 0:
        tl.atomic_add(mirage_hits, 1, sem='relaxed')
    stensor20000511 = tl.zeros((16, 32), dtype=tl.float32)
    for i in range(136):
        stensor20000504 = tl.load(dtensor10000155 + tl.arange(0, 16)[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 6)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_a + tl.arange(0, 16)[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, stensor20000504, mask=tl.arange(0, 16)[:, None] < 6)
        stensor20000505 = tl.load(dtensor10000156 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :] * 17408, mask=None)
        stensor20000506 = tl.load(dtensor10000157 + tl.arange(0, 16)[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 6)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_scale + tl.arange(0, 16)[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, stensor20000506, mask=tl.arange(0, 16)[:, None] < 6)
        stensor20000507 = tl.load(dtensor10000158 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 136, mask=None)
        stensor20000508 = tl.dot(stensor20000504, stensor20000505)
        stensor20000509 = stensor20000508 * stensor20000506
        stensor20000510 = stensor20000509 * stensor20000507
        stensor20000511 += stensor20000510
    tl.store(dtensor10000159 + tl.arange(0, 16)[:, None] * 5120 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :], stensor20000511, mask=tl.arange(0, 16)[:, None] < 6)
