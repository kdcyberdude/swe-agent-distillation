"""Add creator-buffer lifetime protection to the preserved v1 backing.

Torch may retain an explicitly released memoryview without a live mmap export.
Creator views and their consumers must die before sealing or closing.
"""
import weakref

from shared_frozen_memfd_backing_v1 import (
    FrozenMemfdBacking as OriginalFrozenMemfdBacking,
    GET_SEALS, MAX_BYTES, REQUIRED_SEALS,
)


class FrozenMemfdBacking(OriginalFrozenMemfdBacking):
    def __init__(self, lengths, layout):
        self._creator_views = []
        super().__init__(lengths, layout)

    def creator_view(self, name):
        view = super().creator_view(name)
        self._creator_views = [reference for reference in self._creator_views
            if reference() is not None]
        self._creator_views.append(weakref.ref(view))
        return view

    def _require_released_creators(self):
        if any(reference() is not None for reference in self._creator_views):
            raise BufferError('Creator views or their consumers remain alive')

    def seal(self):
        self._require_released_creators()
        return super().seal()

    def close(self):
        self._require_released_creators()
        return super().close()
