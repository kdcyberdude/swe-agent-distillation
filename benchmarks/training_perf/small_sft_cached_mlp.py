"""Bounded one-use BF16 gate/up retention and native-order frozen MLP VJP.

GPU-resident ownership primitive only; no host offload or prefetch policy.
"""


class ReconstructionCache:
    """Charge unique backing stores per entry; sharing across keys is conservative."""
    def __init__(self, *, max_bytes):
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError('Nonnegative explicit cache byte bound required')
        self.max_bytes = max_bytes
        self.entries = {}
        self.bytes = self.peak_bytes = self.saved = self.consumed = self.skipped = 0

    def save(self, torch, key, gate, up):
        if key in self.entries:
            raise ValueError('Unconsumed reconstruction key already exists')
        if (gate.shape != up.shape or gate.dtype != torch.bfloat16 or up.dtype != gate.dtype
                or gate.device != up.device or not gate.is_contiguous() or not up.is_contiguous()):
            raise ValueError('Matching contiguous BF16 gate/up required')
        spans = [(t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in (gate, up)]
        if max(start for start, _ in spans) < min(end for _, end in spans):
            raise ValueError('Disjoint gate/up storage required')
        stores = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in (gate, up)}
        size = sum(stores.values())
        if self.bytes + size > self.max_bytes:
            self.skipped += 1
            return False
        self.entries[key] = (gate.detach(), up.detach(), gate._version, up._version, size)
        self.bytes += size
        self.peak_bytes = max(self.peak_bytes, self.bytes)
        self.saved += 1
        return True

    def take(self, key):
        gate, up, gv, uv, size = self.entries[key]
        if gate._version != gv or up._version != uv:
            raise RuntimeError('Saved reconstruction was mutated before consumption')
        del self.entries[key]
        self.bytes -= size
        self.consumed += 1
        return gate, up

    def assert_drained(self):
        if self.entries or self.bytes or self.saved != self.consumed:
            raise RuntimeError('Reconstruction cache was not consumed exactly once')

    def receipt(self):
        return dict(max_bytes=self.max_bytes, bytes=self.bytes, peak_bytes=self.peak_bytes,
                    saved=self.saved, consumed=self.consumed, skipped=self.skipped, entries=len(self.entries))


def input_vjp(torch, fast, pair, incoming, weights):
    """Consume owned gate/up storage in place; original BF16 rounding and sum."""
    gate, up = pair
    wg, wu, wd = weights
    dm = fast.product(torch, incoming, wd.T)
    fast.gate._kernel[((gate.numel() + 511) // 512,)](
        gate, up, dm, gate, gate, up, gate.numel(), True, 512, enable_fp_fusion=False)
    del dm
    return fast.product(torch, gate, wg.T) + fast.product(torch, up, wu.T)
