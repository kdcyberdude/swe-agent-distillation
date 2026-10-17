import triton
import triton.language as tl

@triton.jit
def custom_kernel_0(dtensor10000009: tl.tensor, dtensor10000005: tl.tensor, dtensor10000006: tl.tensor, dtensor10000007: tl.tensor, dtensor10000008: tl.tensor, mirage_hits: tl.tensor, mirage_last_a: tl.tensor, mirage_last_scale: tl.tensor):
    if tl.program_id(0) == 0:
        tl.atomic_add(mirage_hits, 1, sem='relaxed')
    stensor20000031 = tl.zeros((16, 32), dtype=tl.float32)
    for i in range(40):
        stensor20000024 = tl.load(dtensor10000005 + tl.arange(0, 16)[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 1)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_a + tl.arange(0, 16)[:, None] * 5120 + (i * 128 + tl.arange(0, 128))[None, :] * 1, stensor20000024, mask=tl.arange(0, 16)[:, None] < 1)
        stensor20000025 = tl.load(dtensor10000006 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :] * 5120, mask=None)
        stensor20000026 = tl.load(dtensor10000007 + tl.arange(0, 1)[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=None)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_scale + tl.arange(0, 1)[:, None] * 40 + (i * 1 + tl.arange(0, 1))[None, :] * 1, stensor20000026, mask=None)
        stensor20000027 = tl.load(dtensor10000008 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 40, mask=None)
        stensor20000028 = tl.dot(stensor20000024, stensor20000025)
        stensor20000029 = stensor20000028 * stensor20000026
        stensor20000030 = stensor20000029 * stensor20000027
        stensor20000031 += stensor20000030
    tl.store(dtensor10000009 + tl.arange(0, 16)[:, None] * 34816 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :], stensor20000031, mask=tl.arange(0, 16)[:, None] < 1)
