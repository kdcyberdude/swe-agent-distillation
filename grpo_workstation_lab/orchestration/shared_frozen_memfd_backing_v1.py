"""Two bounded, anonymous CPU backings; no broker, model loader or GPU work.

Layout entries are (region, byte_offset, byte_length). File descriptors are
borrowed: this object owns them. Keep readonly views and their tensor/array
consumers alive until finished, then delete them before closing the backing.
Creation requires the existing system Python with os.memfd_create support.
"""
import fcntl
import mmap
import os
from types import MappingProxyType
import weakref


MAX_BYTES = MappingProxyType({'dense': 58573455360, 'packed': 16535715840})
# Linux UAPI values permit read-only seal inspection under benchmark Python.
GET_SEALS = getattr(fcntl, 'F_GET_SEALS', 1034)
REQUIRED_SEALS = 0x000f  # WRITE | GROW | SHRINK | SEAL


class FrozenMemfdBacking:
    def __init__(self, lengths, layout):
        if set(lengths) != set(MAX_BYTES) or any(type(lengths[key]) is not int
                or not 0 < lengths[key] <= MAX_BYTES[key] for key in MAX_BYTES):
            raise ValueError('Exactly two positive bounded region lengths required')
        checked = {}
        for name, entry in layout.items():
            if not isinstance(name, str) or not name or not isinstance(entry, (tuple, list)) or len(entry) != 3:
                raise ValueError('Named region/offset/length layout entries required')
            region, offset, size = entry
            if region not in MAX_BYTES or type(offset) is not int or type(size) is not int \
                    or offset < 0 or size <= 0 or offset + size > lengths[region]:
                raise ValueError('Layout entry outside bounded region')
            checked[name] = (region, offset, size)
        if {entry[0] for entry in checked.values()} != set(MAX_BYTES):
            raise ValueError('Layout must describe both regions')
        self.lengths = MappingProxyType(dict(lengths))
        self.layout = MappingProxyType(checked)
        self._fds, self._writable, self._readonly = {}, {}, {}
        self._read_views = []
        self._sealed = self._closed = False
        try:
            for region, size in self.lengths.items():
                fd = os.memfd_create('grpo-frozen-' + region,
                    os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
                self._fds[region] = fd
                os.ftruncate(fd, size)
                self._writable[region] = mmap.mmap(fd, size, flags=mmap.MAP_SHARED,
                    prot=mmap.PROT_READ | mmap.PROT_WRITE)
        except BaseException:
            self.close()
            raise

    def fileno(self, region):
        if self._closed:
            raise ValueError('Backing is closed')
        return self._fds[region]

    def creator_view(self, name):
        if self._closed or self._sealed:
            raise ValueError('Creator views require an unsealed open backing')
        region, offset, size = self.layout[name]
        if self._writable[region].closed:
            raise ValueError('Creator mapping released; release remaining views and seal')
        return memoryview(self._writable[region])[offset:offset + size]

    def seal(self):
        if self._closed:
            raise ValueError('Backing is closed')
        if self._sealed:
            return
        # mmap.close refuses live buffer exports. No seals or reader mappings
        # are published until both creator mappings have been released.
        for mapping in self._writable.values():
            if not mapping.closed:
                mapping.close()
        for fd in self._fds.values():
            if fcntl.fcntl(fd, GET_SEALS) & REQUIRED_SEALS != REQUIRED_SEALS:
                fcntl.fcntl(fd, fcntl.F_ADD_SEALS, REQUIRED_SEALS)
        for region, fd in self._fds.items():
            if region not in self._readonly:
                self._readonly[region] = mmap.mmap(fd, self.lengths[region],
                    flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
        self._sealed = True

    def readonly_view(self, name):
        if self._closed or not self._sealed:
            raise ValueError('Readonly views require a sealed open backing')
        region, offset, size = self.layout[name]
        view = memoryview(self._readonly[region])[offset:offset + size]
        # Tensor wrappers may retain their buffer owner even after a caller
        # releases its memoryview. Do not unmap while that owner remains live.
        self._read_views = [reference for reference in self._read_views if reference() is not None]
        self._read_views.append(weakref.ref(view))
        return view

    def close(self):
        if self._closed:
            return
        if any(reference() is not None for reference in self._read_views):
            raise BufferError('Readonly views or their consumers remain alive')
        for mapping in (*self._writable.values(), *self._readonly.values()):
            if not mapping.closed:
                mapping.close()
        for fd in self._fds.values():
            os.close(fd)
        self._closed = True
