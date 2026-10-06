"""Additive V1 caller successor: refuse unmap while any buffer owner survives."""
from contextlib import contextmanager
from types import FunctionType
import weakref

import actual_MLP_dense_cache_BCB_component_v1 as _previous

for _name, _value in _previous.__dict__.items():
    if not _name.startswith('__'):
        globals()[_name] = _value

CONFIG = LAB / 'configs/actual_MLP_dense_cache_BCB_component_v2.json'
for _name, _value in _previous.__dict__.items():
    if isinstance(_value, FunctionType) and _value.__globals__ is _previous.__dict__:
        globals()[_name] = FunctionType(_value.__code__, globals(), argdefs=_value.__defaults__, closure=_value.__closure__)


@contextmanager
def mapped_dense(receipt):
    import torch
    streams, mappings, owners, tensors = [], [], [], {}
    try:
        for name, record in receipt['copied_operands'].items():
            shared.require(shared.digest(record['path']) == record['sha256'], 'Actual dense input bytes changed')
            stream = open(record['path'], 'rb'); streams.append(stream)
            shared.require(os.fstat(stream.fileno()).st_size == record['bytes'], 'Actual dense file size changed')
            mapping = mmap.mmap(stream.fileno(), record['bytes'], access=mmap.ACCESS_READ); mappings.append(mapping)
            view = memoryview(mapping); owners.append(weakref.ref(view))
            tensors[name.split('.')[-2]] = torch.frombuffer(view, dtype=torch.bfloat16).reshape(record['descriptor']['shape'])
            # Torch owns the live export, including Parameter/saved-tensor aliases.
            # Keeping it unreleased also retains the mmap if the close guard raises.
            del view
        yield tensors
        shared.require(all(shared.tensor_sha(tensors[name.split('.')[-2]]) == record['sha256']
            for name, record in receipt['copied_operands'].items()), 'Frozen actual CPU operands changed')
    finally:
        tensors.clear(); gc.collect()
        try:
            shared.require(all(owner() is None for owner in owners), 'Borrowed CPU buffer owner survives; refuse unmap')
            for mapping in mappings: mapping.close()
        finally:
            for stream in streams: stream.close()


execution_gate = FunctionType(_previous.execution_gate.__code__, {**_previous.execution_gate.__globals__, **globals()})
run = FunctionType(_previous.run.__code__, {**_previous.run.__globals__, '_run': run_component})

if __name__ == '__main__':
    parser = ownership.previous.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True); run(parser.parse_args().manifest)
