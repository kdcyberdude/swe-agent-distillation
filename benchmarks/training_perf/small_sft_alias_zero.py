"""Read-only repeated physical zero page for a bounded GEMM traffic screen.

No model integration. A single physical allocation is initialized once and
synchronized before any alias is read; none of the aliases may be written.
"""
import ctypes as C


class Location(C.Structure):
    _fields_ = [('type', C.c_int), ('id', C.c_int)]


class AllocationFlags(C.Structure):
    _fields_ = [('compressionType', C.c_ubyte), ('gpuDirectRDMACapable', C.c_ubyte),
                ('usage', C.c_ushort), ('reserved', C.c_ubyte * 4)]


class AllocationProp(C.Structure):
    _fields_ = [('type', C.c_int), ('requestedHandleTypes', C.c_int),
                ('location', Location), ('win32HandleMetaData', C.c_void_p),
                ('allocFlags', AllocationFlags)]


class AccessDesc(C.Structure):
    _fields_ = [('location', Location), ('flags', C.c_int)]


def driver():
    library = C.CDLL('libcuda.so.1')
    pointer, size, u64 = C.c_void_p, C.c_size_t, C.c_uint64
    signatures = {
        'cuCtxGetDevice': [pointer],
        'cuMemGetAllocationGranularity': [pointer, pointer, C.c_int],
        'cuMemCreate': [pointer, size, pointer, u64],
        'cuMemAddressReserve': [pointer, size, size, u64, u64],
        'cuMemMap': [u64, size, size, u64, u64],
        'cuMemSetAccess': [u64, size, pointer, size],
        'cuMemsetD8_v2': [u64, C.c_ubyte, size],
        'cuCtxSynchronize': [],
        'cuMemUnmap': [u64, size],
        'cuMemAddressFree': [u64, size],
        'cuMemRelease': [u64],
    }
    for name, args in signatures.items():
        function = getattr(library, name)
        function.argtypes, function.restype = args, C.c_int
    return library


def call(library, name, *args):
    result = getattr(library, name)(*args)
    if result:
        raise RuntimeError(f'{name} failed: {result}')


class ZeroAliases:
    def __init__(self, logical_bytes, *, library=None):
        if logical_bytes <= 0 or logical_bytes > 2**30:
            raise ValueError('At most 1 GiB of logical zero input per screen')
        self.library = library if library is not None else driver()
        self.handle, self.address = C.c_uint64(), C.c_uint64()
        self.mapped = 0
        self.reserved = self.created = False
        self.closed = False
        device = C.c_int()
        call(self.library, 'cuCtxGetDevice', C.byref(device))
        prop = AllocationProp(type=1, location=Location(1, device.value))
        granularity = C.c_size_t()
        call(self.library, 'cuMemGetAllocationGranularity', C.byref(granularity), C.byref(prop), 1)
        self.page_bytes = granularity.value
        self.logical_bytes = logical_bytes
        self.virtual_bytes = ((logical_bytes + self.page_bytes - 1) // self.page_bytes) * self.page_bytes
        try:
            call(self.library, 'cuMemCreate', C.byref(self.handle), self.page_bytes, C.byref(prop), 0)
            self.created = True
            call(self.library, 'cuMemAddressReserve', C.byref(self.address), self.virtual_bytes, 0, 0, 0)
            self.reserved = True
            for offset in range(0, self.virtual_bytes, self.page_bytes):
                call(self.library, 'cuMemMap', self.address.value + offset, self.page_bytes, 0, self.handle.value, 0)
                self.mapped += 1
            access = AccessDesc(Location(1, device.value), 3)
            call(self.library, 'cuMemSetAccess', self.address.value, self.page_bytes, C.byref(access), 1)
            call(self.library, 'cuMemsetD8_v2', self.address.value, 0, self.page_bytes)
            call(self.library, 'cuCtxSynchronize')
            access.flags = 1
            call(self.library, 'cuMemSetAccess', self.address.value, self.virtual_bytes, C.byref(access), 1)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.closed:
            return
        call(self.library, 'cuCtxSynchronize')
        for index in range(self.mapped):
            call(self.library, 'cuMemUnmap', self.address.value + index * self.page_bytes, self.page_bytes)
        if self.reserved:
            call(self.library, 'cuMemAddressFree', self.address.value, self.virtual_bytes)
        if self.created:
            call(self.library, 'cuMemRelease', self.handle.value)
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
