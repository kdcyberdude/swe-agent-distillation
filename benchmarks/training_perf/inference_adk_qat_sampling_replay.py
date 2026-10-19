"""CPU diagnostics for the pinned native Philox/flipped-Gumbel draw."""
import numpy as np

MASK32 = (1 << 32) - 1


def philox4x32(counter, key):
    c0, c1, c2, c3 = (np.asarray(c, dtype=np.uint64) for c in counter)
    k0, k1 = map(int, key)
    for _ in range(10):
        a, b = c0 * np.uint64(0xD2511F53), c2 * np.uint64(0xCD9E8D57)
        c0, c1, c2, c3 = ((b >> np.uint64(32)) ^ c1 ^ np.uint64(k0), b & np.uint64(MASK32),
                         (a >> np.uint64(32)) ^ c3 ^ np.uint64(k1), a & np.uint64(MASK32))
        k0, k1 = (k0 + 0x9E3779B9) & MASK32, (k1 + 0xBB67AE85) & MASK32
    return tuple(c.astype(np.uint32) for c in (c0, c1, c2, c3))


def randint(seed, offsets):
    offsets = np.asarray(offsets, dtype=np.uint64)
    zero = np.zeros_like(offsets)
    seed = int(seed) & ((1 << 64) - 1)
    return philox4x32((offsets & np.uint64(MASK32), offsets >> np.uint64(32), zero, zero),
                     (seed & MASK32, seed >> 32))[0]


def uniform(seed, offsets):
    bits = randint(seed, offsets)
    folded = np.where(bits >= np.uint32(1 << 31), bits ^ np.uint32(MASK32), bits)
    return folded.astype(np.float32) * np.float32(4.6566127342e-10)


def noise(seed, position, vocab_size, *, use_fp64=False):
    gumbel_seed = int(randint(seed, position))
    u = np.maximum(uniform(gumbel_seed, np.arange(vocab_size, dtype=np.uint64)),
                   np.float32(4.6566127342e-10))
    if use_fp64:
        u = u.astype(np.float64)  # Same FP32 uniform draws; independent log evaluation.
    return -np.log(-np.log1p(-u))
