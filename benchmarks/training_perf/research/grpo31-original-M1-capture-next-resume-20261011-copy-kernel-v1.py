"""Diagnostic copies only. One CTA publishes each flag after both copies."""
import triton
import triton.language as tl


@triton.jit
def copy_once(X, Y, SavedX, SavedY, Valid, NX: tl.constexpr, NY: tl.constexpr,
              BLOCK: tl.constexpr = 1024):
    # Flags start at one (disarmed) during every dummy/capture/profiling pass.
    # The real, admitted M1 replay is the sole host arm (zero).
    if tl.load(Valid) == 0:
        for base in range(triton.cdiv(max(NX, NY), BLOCK)):
            offsets = base * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(X + offsets, offsets < NX, other=0)
            y = tl.load(Y + offsets, offsets < NY, other=0)
            tl.store(SavedX + offsets, x, offsets < NX)
            tl.store(SavedY + offsets, y, offsets < NY)
        tl.debug_barrier()
        tl.store(Valid, 1)
