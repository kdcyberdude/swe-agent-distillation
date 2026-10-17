"""Read compression support on the two leased GPUs without creating contexts."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(visible) != 2 or any(not s.startswith('GPU-') for s in visible):
        raise ValueError('Exactly two queue-owned GPU UUIDs required')
    driver = C.CDLL('libcuda.so.1')
    for name, types in [('cuInit',[C.c_uint]),('cuCtxGetCurrent',[C.c_void_p]),
                        ('cuDeviceGet',[C.c_void_p,C.c_int]),
                        ('cuDeviceGetAttribute',[C.c_void_p,C.c_int,C.c_int]),
                        ('cuDeviceGetName',[C.c_void_p,C.c_int,C.c_int])]:
        fn = getattr(driver,name)
        fn.argtypes, fn.restype = types,C.c_int

    def call(name,*values):
        status = getattr(driver,name)(*values)
        if status:
            raise RuntimeError(f'{name} failed: {status}')
    call('cuInit',0)
    context = C.c_void_p()
    call('cuCtxGetCurrent',C.byref(context))
    assert context.value is None
    rows = []
    for ordinal, uuid in enumerate(visible):
        device, supported = C.c_int(),C.c_int()
        name = C.create_string_buffer(128)
        call('cuDeviceGet',C.byref(device),ordinal)
        call('cuDeviceGetName',name,128,device.value)
        call('cuDeviceGetAttribute',C.byref(supported),107,device.value)
        rows.append(dict(UUID=uuid,name=name.value.decode(),generic_compression_supported=bool(supported.value)))
    call('cuCtxGetCurrent',C.byref(context))
    assert context.value is None
    args.output.mkdir(parents=True,exist_ok=False)
    result = dict(rows=rows,no_CUDA_context_created=True,no_allocations=True,
                  attribute=107,scope='Read-only CUDA attribute query on the two leased GPUs; no allocation, setting change or speedup claim.')
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
