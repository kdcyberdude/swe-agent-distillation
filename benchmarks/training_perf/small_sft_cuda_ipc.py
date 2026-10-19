"""Minimal current-device CUDA IPC byte API; construction is GPU-lease-only."""
import ctypes as C


ALIGNMENT = 2**21


class Handle(C.Structure):
    _fields_ = [('reserved', C.c_ubyte*64)]


assert C.sizeof(Handle) == 64


class Runtime:
    def __init__(self, library):
        self.lib, self.driver = C.CDLL(str(library)), C.CDLL('libcuda.so.1')
        def bind(lib, name, arguments, result=C.c_int):
            function = getattr(lib, name)
            function.argtypes, function.restype = arguments, result
            return function
        pointer, size = C.c_void_p, C.c_size_t
        bind(self.lib, 'cudaMalloc', [C.POINTER(pointer), size])
        bind(self.lib, 'cudaFree', [pointer])
        bind(self.lib, 'cudaIpcGetMemHandle', [C.POINTER(Handle), pointer])
        bind(self.lib, 'cudaIpcOpenMemHandle', [C.POINTER(pointer), Handle, C.c_uint])
        bind(self.lib, 'cudaIpcCloseMemHandle', [pointer])
        bind(self.lib, 'cudaMemcpyAsync', [pointer, pointer, size, C.c_int, pointer])
        bind(self.lib, 'cudaGetDevice', [C.POINTER(C.c_int)])
        bind(self.lib, 'cudaGetErrorString', [C.c_int], C.c_char_p)
        bind(self.driver, 'cuMemGetAddressRange_v2', [C.POINTER(C.c_uint64), C.POINTER(size), C.c_uint64])

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            raise RuntimeError(f'{name}: {status}: {self.lib.cudaGetErrorString(status).decode()}')

    def device(self):
        result = C.c_int()
        self.call('cudaGetDevice', C.byref(result))
        return result.value

    def allocate(self, requested):
        assert 0 < requested <= 2**31
        rounded = (requested+ALIGNMENT-1)//ALIGNMENT*ALIGNMENT
        pointer = C.c_void_p()
        self.call('cudaMalloc', C.byref(pointer), rounded)
        try:
            base, extent = C.c_uint64(), C.c_size_t()
            status = self.driver.cuMemGetAddressRange_v2(C.byref(base), C.byref(extent), pointer.value)
            assert status == 0, f'cuMemGetAddressRange_v2: {status}'
            assert base.value == pointer.value and extent.value >= rounded, 'Isolated CUDA allocation required'
            handle = Handle()
            self.call('cudaIpcGetMemHandle', C.byref(handle), pointer.value)
            return dict(pointer=pointer.value, allocated_bytes=extent.value, handle=bytes(handle))
        except BaseException:
            self.free(pointer.value)
            raise

    def open(self, handle):
        assert isinstance(handle, bytes) and len(handle) == 64
        result = C.c_void_p()
        # cudaIpcMemLazyEnablePeerAccess; maps into the current device context.
        self.call('cudaIpcOpenMemHandle', C.byref(result), Handle.from_buffer_copy(handle), 1)
        return result.value

    def close(self, pointer):self.call('cudaIpcCloseMemHandle', pointer)
    def free(self, pointer):self.call('cudaFree', pointer)

    def copy(self, destination, source, count, stream):
        assert destination and source and 0 < count <= 2**31
        self.call('cudaMemcpyAsync', destination, source, count, 3, stream)


class Buffers:
    """One owned export and one peer import, with explicit close acknowledgement."""
    def __init__(self, runtime, maximum_bytes):
        self.runtime, self.maximum_bytes = runtime, maximum_bytes
        self.owned = self.imported = None
        self.allocated_peak = self.imports_opened = self.imports_closed = self.allocations_freed = 0

    def allocate(self, size):
        assert self.owned is None and 0 < size <= self.maximum_bytes
        allocation = self.runtime.allocate(size)
        self.allocated_peak = allocation['allocated_bytes']
        if self.allocated_peak > self.maximum_bytes:
            # The handle has not left this method; no peer can have opened it.
            self.runtime.free(allocation['pointer'])
            self.allocations_freed += 1
            raise MemoryError('Physical CUDA allocation exceeds the declared cap')
        self.owned = allocation
        return self.owned['handle']

    def open(self, handle):
        assert self.imported is None
        self.imported = self.runtime.open(handle)
        self.imports_opened += 1
        return self.imported

    def close_import(self):
        if self.imported is not None:
            self.runtime.close(self.imported)
            self.imported = None
            self.imports_closed += 1

    def free_export(self, *, peer_closed):
        assert peer_closed and self.imported is None, 'Peer-close acknowledgement required before exporter free'
        if self.owned is not None:
            self.runtime.free(self.owned['pointer'])
            self.owned = None
            self.allocations_freed += 1

    def receipt(self):
        return dict(allocated_peak_bytes=self.allocated_peak,
            allocated_live_bytes=0 if self.owned is None else self.owned['allocated_bytes'],
            live_imports=int(self.imported is not None), imports_opened=self.imports_opened,
            imports_closed=self.imports_closed, allocations_freed=self.allocations_freed)
