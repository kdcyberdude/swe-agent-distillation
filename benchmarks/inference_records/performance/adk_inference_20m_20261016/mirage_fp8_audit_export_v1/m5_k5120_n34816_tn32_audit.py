import triton
import triton.language as tl

@triton.jit
def custom_kernel_3(dtensor10000039: tl.tensor, dtensor10000035: tl.tensor, dtensor10000036: tl.tensor, dtensor10000037: tl.tensor, dtensor10000038: tl.tensor, mirage_hits: tl.tensor, mirage_last_a: tl.tensor, mirage_last_scale: tl.tensor):
    if tl.program_id(0) == 0:
        tl.atomic_add(mirage_hits, 1, sem='relaxed')
    stensor20000127 = tl.zeros((16, 32), dtype=tl.float32)
    for i in range(40):
        stensor20000120 = tl.load(dtensor10000035 + tl.arange(0, 16)[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 5)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_a + tl.arange(0, 16)[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, stensor20000120, mask=tl.arange(0, 16)[:, None] < 5)
        stensor20000121 = tl.load(dtensor10000036 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :] * 5120, mask=None)
        stensor20000122 = tl.load(dtensor10000037 + tl.arange(0, 16)[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 5)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_scale + tl.arange(0, 16)[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, stensor20000122, mask=tl.arange(0, 16)[:, None] < 5)
        stensor20000123 = tl.load(dtensor10000038 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 40, mask=None)
        stensor20000124 = tl.dot(stensor20000120, stensor20000121)
        stensor20000125 = stensor20000124 * stensor20000122
        stensor20000126 = stensor20000125 * stensor20000123
        stensor20000127 += stensor20000126
    tl.store(dtensor10000039 + tl.arange(0, 16)[:, None] * 34816 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :], stensor20000127, mask=tl.arange(0, 16)[:, None] < 5)
