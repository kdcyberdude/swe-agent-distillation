"""Bounded pinned-byte slabs avoid power-of-two rounding for each root."""
SLAB_BYTES = 256*2**20
MAX_ARENA_BYTES = 20*2**30


class PinnedArena:
    def __init__(self,torch):
        self.torch = torch
        self.buffers = []
        self.offset = SLAB_BYTES
        self.stored_bytes = 0
        self.slabs_allocated = 0
        self.released = False

    def store(self,value):
        assert not self.released
        assert value.is_cuda and value.dtype == self.torch.uint8 and value.is_contiguous()
        size = value.numel()
        assert self.stored_bytes+size <= MAX_ARENA_BYTES
        pieces = []
        copied = 0
        while copied < size:
            if self.offset == SLAB_BYTES:
                self.buffers.append(self.torch.empty(SLAB_BYTES,dtype=self.torch.uint8,
                    device='cpu',pin_memory=True))
                self.offset = 0
                self.slabs_allocated += 1
            count = min(size-copied,SLAB_BYTES-self.offset)
            part = self.buffers[-1][self.offset:self.offset+count]
            part.copy_(value[copied:copied+count],non_blocking=False)
            pieces.append(part)
            copied += count
            self.offset += count
        self.stored_bytes += size
        return tuple(pieces)

    def release(self):
        # Tensor views and PyTorch's pinned-copy event tracking retain storage
        # for any outstanding consumers after the arena drops its references.
        self.buffers.clear()
        self.released = True

    def report(self):
        return dict(stored_bytes=self.stored_bytes,slabs_allocated=self.slabs_allocated,
            slab_bytes=SLAB_BYTES,slab_allocation_bytes=self.slabs_allocated*SLAB_BYTES,
            arena_references_released=self.released)


def load(torch,pieces,device):
    result = torch.empty(sum(p.numel() for p in pieces),device=device,dtype=torch.uint8)
    offset = 0
    for piece in pieces:
        count = piece.numel()
        result[offset:offset+count].copy_(piece,non_blocking=True)
        offset += count
    return result
