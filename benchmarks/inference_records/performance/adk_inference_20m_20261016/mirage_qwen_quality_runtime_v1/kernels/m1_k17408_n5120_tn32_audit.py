import triton
import triton.language as tl

@triton.jit
def custom_kernel_9(dtensor10000099: tl.tensor, dtensor10000095: tl.tensor, dtensor10000096: tl.tensor, dtensor10000097: tl.tensor, dtensor10000098: tl.tensor, mirage_hits: tl.tensor, mirage_last_a: tl.tensor, mirage_last_scale: tl.tensor):
    if tl.program_id(0) == 0:
        tl.atomic_add(mirage_hits, 1, sem='relaxed')
    stensor20000319 = tl.zeros((16, 32), dtype=tl.float32)
    for i in range(136):
        stensor20000312 = tl.load(dtensor10000095 + tl.arange(0, 16)[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, mask=tl.arange(0, 16)[:, None] < 1)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_a + tl.arange(0, 16)[:, None] * 17408 + (i * 128 + tl.arange(0, 128))[None, :] * 1, stensor20000312, mask=tl.arange(0, 16)[:, None] < 1)
        stensor20000313 = tl.load(dtensor10000096 + (i * 128 + tl.arange(0, 128))[:, None] * 1 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :] * 17408, mask=None)
        stensor20000314 = tl.load(dtensor10000097 + tl.arange(0, 1)[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, mask=None)
        if tl.program_id(0) == 0:
            tl.store(mirage_last_scale + tl.arange(0, 1)[:, None] * 136 + (i * 1 + tl.arange(0, 1))[None, :] * 1, stensor20000314, mask=None)
        stensor20000315 = tl.load(dtensor10000098 + (i * 1 + tl.arange(0, 1))[:, None] * 1 + (tl.program_id(0) * 1 + tl.arange(0, 1))[None, :] * 136, mask=None)
        stensor20000316 = tl.dot(stensor20000312, stensor20000313)
        stensor20000317 = stensor20000316 * stensor20000314
        stensor20000318 = stensor20000317 * stensor20000315
        stensor20000319 += stensor20000318
    tl.store(dtensor10000099 + tl.arange(0, 16)[:, None] * 5120 + (tl.program_id(0) * 32 + tl.arange(0, 32))[None, :], stensor20000319, mask=tl.arange(0, 16)[:, None] < 1)
