"""CUDA VMM ABI, initialization ordering and complete alias lifetime checks."""
import ctypes as C
from types import SimpleNamespace

import pytest

from small_sft_alias_zero import AccessDesc, AllocationProp, ZeroAliases
from small_sft_alias_zero_probe import gemm_arguments


class Driver:
    def __init__(self, fail_map=None):
        self.events = []
        self.fail_map = fail_map
        self.maps = 0

    def __getattr__(self, name):
        def invoke(*args):
            self.events.append((name, args))
            if name == 'cuCtxGetDevice':
                args[0]._obj.value = 2
            elif name == 'cuMemGetAllocationGranularity':
                assert args[1]._obj.location.id == 2 and args[2] == 1
                args[0]._obj.value = 65536
            elif name == 'cuMemCreate':
                args[0]._obj.value = 17
            elif name == 'cuMemAddressReserve':
                args[0]._obj.value = 2**40
            elif name == 'cuMemMap':
                self.maps += 1
                if self.maps == self.fail_map:
                    return 1
            elif name == 'cuMemSetAccess':
                self.events[-1] = (name, (*args[:2], args[2]._obj.flags, args[3]))
            return 0
        return invoke


def test_installed_64_bit_abi():
    assert C.sizeof(AllocationProp) == 32
    assert AllocationProp.location.offset == 8
    assert AllocationProp.win32HandleMetaData.offset == 16
    assert AllocationProp.allocFlags.offset == 24
    assert C.sizeof(AccessDesc) == 12


def test_initialize_once_then_read_only_all_aliases():
    driver = Driver()
    with ZeroAliases(2 * 65536 + 17, library=driver) as zero:
        assert zero.logical_bytes == 131089 and zero.virtual_bytes == 196608
        assert zero.mapped == 3 and zero.page_bytes == 65536
        events = driver.events
        maps = [args for name, args in events if name == 'cuMemMap']
        assert maps == [(2**40 + i * 65536, 65536, 0, 17, 0) for i in range(3)]
        assert events[-4:] == [
            ('cuMemSetAccess', (2**40, 65536, 3, 1)),
            ('cuMemsetD8_v2', (2**40, 0, 65536)),
            ('cuCtxSynchronize', ()),
            ('cuMemSetAccess', (2**40, 196608, 1, 1)),
        ]
    assert driver.events[-6:] == [
        ('cuCtxSynchronize', ()),
        *[('cuMemUnmap', (2**40 + i * 65536, 65536)) for i in range(3)],
        ('cuMemAddressFree', (2**40, 196608)), ('cuMemRelease', (17,)),
    ]
    count = len(driver.events)
    zero.close()
    assert len(driver.events) == count


def test_failed_partial_mapping_releases_only_owned_resources():
    driver = Driver(fail_map=2)
    with pytest.raises(RuntimeError, match='cuMemMap failed: 1'):
        ZeroAliases(3 * 65536, library=driver)
    assert driver.events[-4:] == [
        ('cuCtxSynchronize', ()), ('cuMemUnmap', (2**40, 65536)),
        ('cuMemAddressFree', (2**40, 3 * 65536)), ('cuMemRelease', (17,)),
    ]


@pytest.mark.parametrize('size', (0, -1, 2**30 + 1))
def test_reject_outside_bounded_screen(size):
    driver = Driver()
    with pytest.raises(ValueError):
        ZeroAliases(size, library=driver)
    assert not driver.events


@pytest.mark.parametrize('product', ('dQ', 'dK', 'dV'))
def test_full_gradient_gemm_descriptors(product):
    left = SimpleNamespace(data_ptr=lambda: 101, stride=lambda axis: (512, 4096)[axis])
    output = SimpleNamespace(data_ptr=lambda: 303, stride=lambda axis: 32212*512)
    d = gemm_arguments(product=product, rows=2048, end=32212, heads=4,
                       left=left, zero=202, output=output)
    accumulate = product != 'dQ'
    assert d == dict(transa=0, transb=int(accumulate), m=512,
                     n=32212 if accumulate else 2048, k=2048 if accumulate else 32212,
                     a=101, lda=4096, stride_a=512, b=202, ldb=32212,
                     stride_b=2048*32212, c=303, ldc=512, stride_c=32212*512,
                     ctype=0 if accumulate else 14, beta=float(accumulate), heads=4)
